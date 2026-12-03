# Base de Dados — Pênaltis StatsBomb Open Data (2022–2026)

## Fonte e Atribuição

Os dados foram coletados diretamente do repositório público **StatsBomb Open Data** (`https://github.com/statsbomb/open-data`), utilizando todas as competições com temporadas entre **2021/22 e 2025** (1.309 partidas processadas, resultando em **628 cobranças de pênalti** distribuídas em 16 competições com ocorrências — as 6 partidas disponíveis da MLS 2023 não registraram pênaltis).

- **Script coletor:** [`scripts/coletar_dados_statsbomb.py`](../scripts/coletar_dados_statsbomb.py)
- **Como reexecutar a coleta:**
  ```bash
  python scripts/coletar_dados_statsbomb.py
  ```

## Arquivos Gerados

| Arquivo | Formato | Descrição |
|---|---|---|
| `penaltis_statsbomb_2022_2026.csv` | CSV (UTF-8) | Base tabular principal com 628 cobranças e 46 colunas. |
| `penaltis_statsbomb_2022_2026.xlsx` | Excel (`.xlsx`) | Planilha com duas abas: `penaltis` (base completa) e `resumo_competicoes` (agregado por competição). |
| `penaltis_statsbomb_raw.json` | JSON (UTF-8) | Recorte bruto preservado com os eventos `Shot` (pênalti), `Goal Keeper` relacionado e metadados da partida. |

---

## Resumo Quantitativo da Base

- **Total de cobranças:** 628 (376 durante o jogo; 252 em disputas de pênaltis)
- **Batedores únicos:** 408 (`Right Foot`: 493 | `Left Foot`: 135)
- **Goleiros únicos:** 197
- **Gols convertidos:** 457 (72,77%)
- **Defesas (incluindo bolas desviadas na trave):** 114 (18,15%) — `Defendido`: 108, `Defendido (trave)`: 6
- **Outros desfechos:** `Trave`: 31, `Fora`: 26
- **Técnica registrada do goleiro (nos chutes no gol, n = 571):** `Diving`: 487 (85,29%) | `Standing`: 84 (14,71%) | sem registro (`NaN`, chutes para fora/trave): 57

### Cobranças por Competição

| Competição | Cobranças | Gols | Defesas | Disputa de Pênaltis | Durante o Jogo |
|---|---:|---:|---:|---:|---:|
| Copa Africana 2023 | 82 | 61 | 10 | 60 | 22 |
| Copa do Mundo Feminina 2023 | 70 | 48 | 11 | 43 | 27 |
| Copa do Mundo 2022 | 64 | 43 | 15 | 41 | 23 |
| Liga F Feminina (ESP) 2023/24 | 52 | 39 | 12 | 0 | 52 |
| Euro Feminina 2025 | 51 | 28 | 15 | 37 | 14 |
| Copa América 2024 | 49 | 32 | 9 | 39 | 10 |
| Serie A Feminina (ITA) 2023/24 | 47 | 38 | 7 | 0 | 47 |
| Indian Super League 2021/22 | 42 | 30 | 10 | 8 | 34 |
| NWSL Feminina (EUA) 2023 | 40 | 35 | 2 | 0 | 40 |
| Eurocopa 2024 | 36 | 28 | 7 | 24 | 12 |
| Bundesliga Feminina 2023/24 | 34 | 27 | 6 | 0 | 34 |
| WSL Feminina (ING) 2023/24 | 23 | 18 | 4 | 0 | 23 |
| Ligue 1 2022/23 | 11 | 6 | 3 | 0 | 11 |
| Euro Feminina 2022 | 10 | 8 | 2 | 0 | 10 |
| Ligue 1 2021/22 | 9 | 8 | 1 | 0 | 9 |
| Bundesliga 2023/24 | 8 | 8 | 0 | 0 | 8 |

---

## Dicionário de Colunas

### Perspectiva das Zonas do Gol (3×3)

> **Atenção à convenção espacial:** na StatsBomb, o gol vai de `y = 36` (esquerda do batedor) até `y = 44` (direita do batedor), e o travessão fica em `z = 2,67` m. Como o foco deste projeto é a **tomada de decisão do goleiro**, a base fornece **ambas** as perspectivas explícitas:
> - `lado_batedor` / `zona_batedor`: perspectiva de quem chuta (`y < 38,67` → `Esquerda`, `38,67 ≤ y ≤ 41,33` → `Centro`, `y > 41,33` → `Direita`).
> - `lado_goleiro` / `zona_goleiro`: espelho horizontal para o goleiro de frente para o batedor (`Esquerda` do batedor = `Direita` do goleiro; `Direita` do batedor = `Esquerda` do goleiro; `Centro` permanece `Centro`).
> - `altura`: `Baixo` (`z < 0,89`), `Meio` (`0,89 ≤ z < 1,78`), `Alto` (`z ≥ 1,78`).

### Metadados e Contexto

| Coluna | Descrição |
|---|---|
| `match_id`, `event_id` | Identificadores únicos da partida e do evento de chute na StatsBomb. |
| `competicao_id`, `temporada_id` | IDs da competição e temporada na StatsBomb. |
| `competicao`, `competicao_pt` | Nome original da competição e nome padronizado em português. |
| `temporada`, `genero`, `fase` | Temporada, gênero (`male`/`female`) e fase da competição. |
| `data`, `time_casa`, `time_fora`, `jogo` | Data da partida (`YYYY-MM-DD`), mandante, visitante e confronto formatado. |
| `periodo`, `minuto`, `segundo` | Período (`1`–`4` tempo normal/prorrogação; `5` disputa de pênaltis) e cronômetro. |
| `situacao` | `"Durante o jogo"` (`periodo < 5`) ou `"Disputa de pênaltis"` (`periodo == 5`). |
| `placar_batedor_antes`, `placar_goleiro_antes`, `diferenca_placar_antes` | Placar acumulado antes da cobrança (para `periodo < 5`; na disputa de pênaltis reflete o placar ao fim do jogo). |

### Jogadores, Ações e Resultado

| Coluna | Descrição |
|---|---|
| `batedor_id`, `batedor`, `time_batedor` | ID, nome e equipe do batedor. |
| `pe_chute`, `tecnica_chute` | Pé utilizado (`Right Foot` / `Left Foot`) e técnica do chute. |
| `goleiro_id`, `goleiro`, `time_goleiro` | ID, nome e equipe do goleiro (com fallback via `Starting XI` / `Substitution` quando ausente no evento). |
| `goleiro_tecnica`, `goleiro_posicao`, `goleiro_tipo`, `goleiro_desfecho` | Técnica (`Diving`, `Standing`), posição inicial, tipo e desfecho registrados no evento `Goal Keeper`. |
| `duracao_s`, `statsbomb_xg` | Duração registrada do chute (s) e xG atribuído pela StatsBomb. |
| `end_x`, `end_y`, `end_z` | Coordenadas finais do chute no sistema da StatsBomb. |
| `lado_batedor`, `lado_goleiro`, `altura` | Lado (nas duas perspectivas) e faixa de altura da trajetória. |
| `zona_batedor`, `zona_goleiro` | Zona 3×3 combinada (`"{altura} · {lado}"`) nas duas perspectivas. |
| `resultado_en`, `resultado` | Desfecho original (`Goal`, `Saved`, etc.) e traduzido para português. |
| `gol`, `defendido` | Indicadores binários (`1` ou `0`) de gol convertido e de defesa do goleiro (`Saved`, `Saved to Post`, `Saved Off Target`). |

---

## Limitações Conhecidas da Base

1. **Direção do mergulho quando sai gol:** a StatsBomb registra se o goleiro mergulhou (`Diving`) ou ficou em pé (`Standing`), mas **não registra para qual lado o goleiro pulou** quando o chute entra no gol. Apenas nas defesas há certeza geométrica de que o goleiro foi na direção da bola.
2. **Cobertura parcial de ligas nacionais:** na StatsBomb Open Data, competições como `1. Bundesliga 2023/24` e `Ligue 1 2021/22`–`2022/23` contêm apenas partidas de equipes específicas (Bayer Leverkusen e PSG, respectivamente).
3. **Amostra por jogador:** como 628 cobranças se distribuem entre 408 batedores e 197 goleiros, a maioria dos atletas possui poucas ocorrências individuais, exigindo regularização / suavização estatística na modelagem.
