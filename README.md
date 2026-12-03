# Simulador de Pênaltis para Goleiros — Pesquisa Operacional Aplicada

🔗 **Acesse o simulador publicado:** https://fealvesz2.github.io/po-aplicada-trabalho/

Projeto de **Pesquisa Operacional Aplicada** utilizando **Teoria dos Jogos** (jogo de soma zero `9 × 9`), **Programação Linear (Simplex)** e **Regressão Logística Regularizada (5-fold CV)** com foco em **apoio à decisão e previsibilidade para goleiros** na defesa de cobranças de pênaltis — incluindo a aba interativa **`🎮 Jogo de Pênaltis`**, onde o jogador escolhe um batedor e um canto do gol para defender contra um algoritmo aleatório calibrado pela base histórica real.

---

## Estrutura do Repositório

| Caminho | Descrição |
|---|---|
| `index.html` | Simulador web standalone com 7 abas (inclui o **`🎮 Jogo de Pênaltis`** estocástico; funciona online e offline, sem servidor ou banco externo). |
| `assets/logo_ufabc.svg` | Logotipo vetorial oficial da UFABC embutido offline no `index.html`. |
| `scripts/coletar_dados_statsbomb.py` | Coleta e trata as 628 cobranças de pênaltis da StatsBomb Open Data (2022–2026). |
| `scripts/gerar_simulador_goleiro.py` | Treina o modelo logístico, valida a PL no SciPy (`linprog`) e gera o `index.html`. |
| `data/penaltis_statsbomb_2022_2026.csv` | Base tabular principal (628 cobranças, 46 colunas). |
| `data/penaltis_statsbomb_2022_2026.xlsx` | Planilha Excel com abas `penaltis` e `resumo_competicoes`. |
| `data/penaltis_statsbomb_raw.json` | Recorte bruto dos eventos `Shot` (pênalti) e `Goal Keeper` da StatsBomb. |
| `data/README.md` | Dicionário de colunas e estatísticas descritivas da base. |

---

## Como Reproduzir Localmente

```bash
# 1. (Opcional) Coletar novamente os dados na StatsBomb Open Data
python scripts/coletar_dados_statsbomb.py

# 2. Treinar o modelo, validar a PL e regerar o index.html
python scripts/gerar_simulador_goleiro.py
```

---

## Fonte dos Dados

Dados extraídos do repositório público **StatsBomb Open Data** (`https://github.com/statsbomb/open-data`), abrangendo 1.309 partidas de competições entre 2021/22 e 2025 (628 cobranças de pênaltis, 408 batedores e 197 goleiros).
