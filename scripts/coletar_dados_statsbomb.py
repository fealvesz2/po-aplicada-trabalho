"""Coletor de pênaltis do StatsBomb Open Data (temporadas 2021/22 a 2025).

Baixa competições, partidas e eventos da API estática do StatsBomb Open Data,
extrai todas as cobranças de pênalti com eventos de goleiro relacionados,
calcula as zonas 3x3 (perspectiva do batedor e do goleiro) e salva os dados
estruturados em CSV, XLSX e JSON bruto compacto dentro de `data/`.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
TARGET_YEARS = ("2022", "2023", "2024", "2025", "2026")
MAX_WORKERS = 16
MAX_RETRIES = 3
REQUEST_TIMEOUT = 30

COMPETICAO_PT_MAP: dict[tuple[int, int], str] = {
    (1238, 108): "Indian Super League 2021/22",
    (7, 108): "Ligue 1 2021/22",
    (43, 106): "Copa do Mundo 2022",
    (53, 106): "Euro Feminina 2022",
    (7, 235): "Ligue 1 2022/23",
    (1267, 107): "Copa Africana 2023",
    (44, 107): "Major League Soccer 2023",
    (49, 107): "NWSL Feminina (EUA) 2023",
    (72, 107): "Copa do Mundo Feminina 2023",
    (9, 281): "Bundesliga 2023/24",
    (37, 281): "WSL Feminina (ING) 2023/24",
    (135, 281): "Bundesliga Feminina 2023/24",
    (182, 281): "Liga F Feminina (ESP) 2023/24",
    (131, 281): "Serie A Feminina (ITA) 2023/24",
    (223, 282): "Copa América 2024",
    (55, 282): "Eurocopa 2024",
    (53, 315): "Euro Feminina 2025",
}

OUTCOME_PT_MAP: dict[str, str] = {
    "Goal": "Gol",
    "Saved": "Defendido",
    "Saved to Post": "Defendido (trave)",
    "Saved Off Target": "Defendido (fora)",
    "Post": "Trave",
    "Off T": "Fora",
    "Wayward": "Fora (torto)",
    "Blocked": "Bloqueado",
}

SAVED_OUTCOMES = {"Saved", "Saved to Post", "Saved Off Target"}
MIRROR_SIDE = {"Esquerda": "Direita", "Direita": "Esquerda", "Centro": "Centro"}

_thread_local = threading.local()


def get_session() -> requests.Session:
    """Retorna uma sessão HTTP isolada por thread."""
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers.update({"User-Agent": "po-aplicada-penaltis-collector/1.0"})
        _thread_local.session = session
    return _thread_local.session


def fetch_json(relative_path: str) -> Any:
    """Baixa e desserializa um JSON da StatsBomb com retry e backoff exponencial."""
    url = f"{BASE_URL}/{relative_path}"
    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = get_session().get(url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * (2 ** (attempt - 1)))
    raise RuntimeError(f"Falha ao baixar {url} após {MAX_RETRIES} tentativas: {last_exc}")


def classify_zone(end_location: list[float] | None) -> dict[str, Any]:
    """Classifica end_location [x, y, z] nas zonas 3x3 (visão batedor e goleiro)."""
    if not end_location:
        return {
            "end_x": None,
            "end_y": None,
            "end_z": None,
            "lado_batedor": None,
            "lado_goleiro": None,
            "altura": None,
            "zona_batedor": None,
            "zona_goleiro": None,
        }

    end_x = float(end_location[0]) if len(end_location) > 0 and end_location[0] is not None else None
    end_y = float(end_location[1]) if len(end_location) > 1 and end_location[1] is not None else None
    end_z = float(end_location[2]) if len(end_location) > 2 and end_location[2] is not None else None

    if end_y is not None:
        lado_batedor = "Esquerda" if end_y < 38.67 else "Direita" if end_y > 41.33 else "Centro"
        lado_goleiro = MIRROR_SIDE[lado_batedor]
    else:
        lado_batedor = None
        lado_goleiro = None

    if end_z is not None:
        altura = "Baixo" if end_z < 0.89 else "Meio" if end_z < 1.78 else "Alto"
    else:
        altura = None

    zona_batedor = f"{altura} · {lado_batedor}" if altura and lado_batedor else None
    zona_goleiro = f"{altura} · {lado_goleiro}" if altura and lado_goleiro else None

    return {
        "end_x": end_x,
        "end_y": end_y,
        "end_z": end_z,
        "lado_batedor": lado_batedor,
        "lado_goleiro": lado_goleiro,
        "altura": altura,
        "zona_batedor": zona_batedor,
        "zona_goleiro": zona_goleiro,
    }


def extract_penalties_from_match(
    match_meta: dict[str, Any],
    comp_meta: dict[str, Any],
    events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extrai cobranças de pênalti e eventos relacionados de uma partida."""
    events_by_id = {e.get("id"): e for e in events if e.get("id")}
    gk_reverse_map: dict[str, dict[str, Any]] = {}
    for ev in events:
        if ev.get("type", {}).get("name") == "Goal Keeper":
            for rel_id in ev.get("related_events") or []:
                gk_reverse_map[rel_id] = ev

    home_team = match_meta.get("home_team", {}) or {}
    away_team = match_meta.get("away_team", {}) or {}
    home_id = home_team.get("home_team_id")
    away_id = away_team.get("away_team_id")
    home_name = home_team.get("home_team_name") or ""
    away_name = away_team.get("away_team_name") or ""

    scores: dict[int, int] = {}
    if home_id is not None:
        scores[home_id] = 0
    if away_id is not None:
        scores[away_id] = 0

    active_gk: dict[int, tuple[int | None, str | None]] = {}

    comp_id = int(comp_meta["competition_id"])
    season_id = int(comp_meta["season_id"])
    comp_name = comp_meta.get("competition_name", "")
    season_name = comp_meta.get("season_name", "")
    comp_pt = COMPETICAO_PT_MAP.get((comp_id, season_id), f"{comp_name} {season_name}".strip())
    gender = comp_meta.get("competition_gender", "")
    stage_name = (match_meta.get("competition_stage") or {}).get("name", "")
    match_date = match_meta.get("match_date", "")
    match_id = int(match_meta["match_id"])
    jogo = f"{home_name} x {away_name}"

    rows: list[dict[str, Any]] = []
    raw_records: list[dict[str, Any]] = []

    for ev in events:
        ev_type = (ev.get("type") or {}).get("name")
        ev_team = ev.get("team") or {}
        ev_team_id = ev_team.get("id")
        period = int(ev.get("period") or 0)

        if ev_type == "Starting XI" and ev_team_id is not None:
            lineup = (ev.get("tactics") or {}).get("lineup") or []
            for entry in lineup:
                pos = entry.get("position") or {}
                if pos.get("id") == 1 or pos.get("name") == "Goalkeeper":
                    p = entry.get("player") or {}
                    active_gk[ev_team_id] = (p.get("id"), p.get("name"))
                    break

        elif ev_type == "Substitution" and ev_team_id is not None:
            pos = ev.get("position") or {}
            leaving_id = (ev.get("player") or {}).get("id")
            replacement = (ev.get("substitution") or {}).get("replacement") or {}
            current_gk_id = active_gk.get(ev_team_id, (None, None))[0]
            if pos.get("id") == 1 or pos.get("name") == "Goalkeeper" or (
                current_gk_id is not None and leaving_id == current_gk_id
            ):
                active_gk[ev_team_id] = (replacement.get("id"), replacement.get("name"))

        shot = ev.get("shot") or {}
        is_penalty = ev_type == "Shot" and (shot.get("type") or {}).get("name") == "Penalty"

        if is_penalty:
            kicker_team_id = ev_team_id
            kicker_team_name = ev_team.get("name") or ""
            if kicker_team_id == home_id:
                defending_team_id = away_id
                defending_team_name = away_name
            elif kicker_team_id == away_id:
                defending_team_id = home_id
                defending_team_name = home_name
            else:
                defending_team_id = None
                defending_team_name = ""

            gk_event: dict[str, Any] | None = None
            for rel_id in ev.get("related_events") or []:
                rel_ev = events_by_id.get(rel_id)
                if rel_ev and (rel_ev.get("type") or {}).get("name") == "Goal Keeper":
                    gk_event = rel_ev
                    break
            if gk_event is None and ev.get("id") in gk_reverse_map:
                gk_event = gk_reverse_map[ev["id"]]

            gk_data = (gk_event.get("goalkeeper") or {}) if gk_event else {}
            gk_player = (gk_event.get("player") or {}) if gk_event else {}
            gk_team = (gk_event.get("team") or {}) if gk_event else {}

            gk_id = gk_player.get("id")
            gk_name = gk_player.get("name")
            if not gk_name and defending_team_id in active_gk:
                gk_id, gk_name = active_gk[defending_team_id]

            gk_team_name = gk_team.get("name") or defending_team_name

            placar_batedor = scores.get(kicker_team_id, 0) if kicker_team_id is not None else 0
            placar_goleiro = scores.get(defending_team_id, 0) if defending_team_id is not None else 0

            outcome_en = (shot.get("outcome") or {}).get("name") or ""
            resultado = OUTCOME_PT_MAP.get(outcome_en, outcome_en)
            zone_info = classify_zone(shot.get("end_location"))
            kicker = ev.get("player") or {}

            rows.append(
                {
                    "match_id": match_id,
                    "event_id": ev.get("id"),
                    "event_index": int(ev.get("index") or 0),
                    "competicao_id": comp_id,
                    "temporada_id": season_id,
                    "competicao": comp_name,
                    "competicao_pt": comp_pt,
                    "temporada": season_name,
                    "genero": gender,
                    "fase": stage_name,
                    "data": match_date,
                    "time_casa": home_name,
                    "time_fora": away_name,
                    "jogo": jogo,
                    "periodo": period,
                    "minuto": int(ev.get("minute") or 0),
                    "segundo": int(ev.get("second") or 0),
                    "situacao": "Disputa de pênaltis" if period == 5 else "Durante o jogo",
                    "placar_batedor_antes": placar_batedor,
                    "placar_goleiro_antes": placar_goleiro,
                    "diferenca_placar_antes": placar_batedor - placar_goleiro,
                    "batedor_id": kicker.get("id"),
                    "batedor": kicker.get("name"),
                    "time_batedor": kicker_team_name,
                    "pe_chute": (shot.get("body_part") or {}).get("name"),
                    "tecnica_chute": (shot.get("technique") or {}).get("name"),
                    "goleiro_id": gk_id,
                    "goleiro": gk_name,
                    "time_goleiro": gk_team_name,
                    "goleiro_tecnica": (gk_data.get("technique") or {}).get("name"),
                    "goleiro_posicao": (gk_data.get("position") or {}).get("name"),
                    "goleiro_tipo": (gk_data.get("type") or {}).get("name"),
                    "goleiro_desfecho": (gk_data.get("outcome") or {}).get("name"),
                    "duracao_s": ev.get("duration"),
                    "statsbomb_xg": shot.get("statsbomb_xg"),
                    **zone_info,
                    "resultado_en": outcome_en,
                    "resultado": resultado,
                    "gol": 1 if outcome_en == "Goal" else 0,
                    "defendido": 1 if outcome_en in SAVED_OUTCOMES else 0,
                }
            )

            raw_records.append(
                {
                    "match": {
                        "match_id": match_id,
                        "match_date": match_date,
                        "competition_id": comp_id,
                        "season_id": season_id,
                        "competition_name": comp_name,
                        "competition_pt": comp_pt,
                        "season_name": season_name,
                        "competition_gender": gender,
                        "competition_stage": stage_name,
                        "home_team": home_name,
                        "away_team": away_name,
                    },
                    "shot_event": ev,
                    "goalkeeper_event": gk_event,
                }
            )

        # Atualizar placar após processar o evento (apenas tempo normal/prorrogação, period < 5)
        if period < 5 and ev_team_id is not None:
            if ev_type == "Shot" and (shot.get("outcome") or {}).get("name") == "Goal":
                scores[ev_team_id] = scores.get(ev_team_id, 0) + 1
            elif ev_type == "Own Goal For":
                scores[ev_team_id] = scores.get(ev_team_id, 0) + 1

    return rows, raw_records


def process_match_task(task: tuple[dict[str, Any], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Baixa os eventos de uma partida e extrai suas cobranças de pênalti."""
    comp_meta, match_meta = task
    match_id = int(match_meta["match_id"])
    events = fetch_json(f"events/{match_id}.json")
    return extract_penalties_from_match(match_meta, comp_meta, events)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Consultando competitions.json na StatsBomb Open Data...")
    competitions = fetch_json("competitions.json")
    selected_comps = [
        c
        for c in competitions
        if any(year in str(c.get("season_name", "")) for year in TARGET_YEARS)
    ]
    selected_comps.sort(key=lambda c: (str(c.get("season_name", "")), str(c.get("competition_name", ""))))
    print(f"Competições-temporadas selecionadas (2022–2026): {len(selected_comps)}")

    match_tasks: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for comp in selected_comps:
        cid = comp["competition_id"]
        sid = comp["season_id"]
        matches = fetch_json(f"matches/{cid}/{sid}.json")
        comp_pt = COMPETICAO_PT_MAP.get((int(cid), int(sid)), f"{comp.get('competition_name')} {comp.get('season_name')}")
        print(f"  - {comp_pt}: {len(matches)} partidas")
        for m in matches:
            match_tasks.append((comp, m))

    print(f"Total de partidas a baixar: {len(match_tasks)} (workers={MAX_WORKERS})...")
    all_rows: list[dict[str, Any]] = []
    all_raw: list[dict[str, Any]] = []
    failures: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_match = {executor.submit(process_match_task, task): task for task in match_tasks}
        completed = 0
        total = len(match_tasks)
        for fut in concurrent.futures.as_completed(future_to_match):
            completed += 1
            _, match_meta = future_to_match[fut]
            mid = match_meta["match_id"]
            try:
                rows, raw_records = fut.result()
                all_rows.extend(rows)
                all_raw.extend(raw_records)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"match_id={mid}: {exc}")
            if completed % 200 == 0 or completed == total:
                print(f"  Progresso: {completed}/{total} partidas processadas ({len(all_rows)} pênaltis)")

    if failures:
        print(f"ERRO: {len(failures)} partida(s) falharam no download:", file=sys.stderr)
        for err in failures[:20]:
            print(f"  * {err}", file=sys.stderr)
        return 1

    # Ordenação determinística
    all_rows.sort(
        key=lambda r: (
            str(r["data"]),
            int(r["match_id"]),
            int(r["periodo"]),
            int(r["minuto"]),
            int(r["segundo"]),
            int(r["event_index"]),
        )
    )
    all_raw.sort(
        key=lambda r: (
            str(r["match"]["match_date"]),
            int(r["match"]["match_id"]),
            int(r["shot_event"].get("period") or 0),
            int(r["shot_event"].get("minute") or 0),
            int(r["shot_event"].get("second") or 0),
            int(r["shot_event"].get("index") or 0),
        )
    )

    ordered_columns = [
        "match_id",
        "event_id",
        "competicao_id",
        "temporada_id",
        "competicao",
        "competicao_pt",
        "temporada",
        "genero",
        "fase",
        "data",
        "time_casa",
        "time_fora",
        "jogo",
        "periodo",
        "minuto",
        "segundo",
        "situacao",
        "placar_batedor_antes",
        "placar_goleiro_antes",
        "diferenca_placar_antes",
        "batedor_id",
        "batedor",
        "time_batedor",
        "pe_chute",
        "tecnica_chute",
        "goleiro_id",
        "goleiro",
        "time_goleiro",
        "goleiro_tecnica",
        "goleiro_posicao",
        "goleiro_tipo",
        "goleiro_desfecho",
        "duracao_s",
        "statsbomb_xg",
        "end_x",
        "end_y",
        "end_z",
        "lado_batedor",
        "lado_goleiro",
        "altura",
        "zona_batedor",
        "zona_goleiro",
        "resultado_en",
        "resultado",
        "gol",
        "defendido",
    ]

    df = pd.DataFrame(all_rows)[ordered_columns]

    csv_path = data_dir / "penaltis_statsbomb_2022_2026.csv"
    xlsx_path = data_dir / "penaltis_statsbomb_2022_2026.xlsx"
    raw_path = data_dir / "penaltis_statsbomb_raw.json"

    df.to_csv(csv_path, index=False, encoding="utf-8")

    resumo_comp = (
        df.groupby(["competicao_id", "temporada_id", "competicao_pt", "competicao", "temporada", "genero"], dropna=False)
        .agg(
            cobrancas=("event_id", "count"),
            gols=("gol", "sum"),
            defesas=("defendido", "sum"),
            disputa_penaltis=("situacao", lambda s: int((s == "Disputa de pênaltis").sum())),
            durante_jogo=("situacao", lambda s: int((s == "Durante o jogo").sum())),
            batedores_unicos=("batedor", "nunique"),
            goleiros_unicos=("goleiro", "nunique"),
        )
        .reset_index()
        .sort_values(["cobrancas", "competicao_pt"], ascending=[False, True])
    )
    resumo_comp["taxa_gol"] = (resumo_comp["gols"] / resumo_comp["cobrancas"]).round(4)
    resumo_comp["taxa_defesa"] = (resumo_comp["defesas"] / resumo_comp["cobrancas"]).round(4)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="penaltis", index=False)
        resumo_comp.to_excel(writer, sheet_name="resumo_competicoes", index=False)

    with raw_path.open("w", encoding="utf-8") as f:
        json.dump(all_raw, f, ensure_ascii=False, indent=2)

    print(f"\nConcluído! {len(df)} cobranças salvas em:")
    print(f"  - {csv_path}")
    print(f"  - {xlsx_path}")
    print(f"  - {raw_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
