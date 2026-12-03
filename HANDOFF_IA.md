# Handoff Técnico para IA — Simulador de Pênaltis para Goleiros (PO Aplicada)

Este documento existe para que **qualquer integrante do grupo ou outra IA** (em outro computador ou nova sessão) consiga entender rapidamente o projeto, alterar o simulador sem quebrar a lógica matemática e republicar o site.

---

## 1. Contexto e Links Oficiais

- **Objetivo do trabalho:** Pesquisa Operacional Aplicada com **Teoria dos Jogos** (jogo de soma zero `9 × 9`) + **Programação Linear (Simplex)** + **Regressão Logística Regularizada**, voltado para **apoio à decisão e previsibilidade de goleiros** na defesa de pênaltis.
- **Público-alvo da ferramenta:** goleiros e comissão técnica (e apresentação acadêmica da disciplina em ~10 minutos).
- **Site publicado (GitHub Pages):** https://fealvesz2.github.io/po-aplicada-trabalho/
- **Repositório GitHub:** https://github.com/fealvesz2/po-aplicada-trabalho
- **Base de dados:** StatsBomb Open Data (628 pênaltis de 16 competições entre 2021/22 e 2025, 408 batedores, 197 goleiros).

---

## 2. Regra de Ouro e Mapa de Arquivos

> **REGRA DE OURO:** **`scripts/gerar_simulador_goleiro.py` é a fonte da verdade do simulador.**
> O arquivo `index.html` é **gerado automaticamente** por ele (com o JSON do modelo treinado e dos 628 pênaltis embutidos). Nunca edite apenas o `index.html` manualmente sem atualizar `HTML_TEMPLATE` dentro de `scripts/gerar_simulador_goleiro.py`, senão suas alterações serão sobrescritas na próxima geração.

| Arquivo | Função |
|---|---|
| `scripts/gerar_simulador_goleiro.py` | Lê o CSV, treina a regressão logística (5-fold CV), valida a PL no SciPy (`linprog`) e gera o `index.html` standalone. |
| `scripts/coletar_dados_statsbomb.py` | Script reprodutível que baixa os eventos da StatsBomb Open Data e gera os arquivos em `data/`. |
| `index.html` | Aplicação web standalone (~396 KB). Roda 100% no navegador (online ou offline), sem servidor ou banco externo. |
| `assets/logo_ufabc.svg` | Logotipo vetorial oficial da UFABC (embutido em base64 no `index.html` durante a geração). |
| `data/penaltis_statsbomb_2022_2026.csv` | Base tabular principal (628 cobranças × 46 colunas). |
| `data/penaltis_statsbomb_2022_2026.xlsx` | Planilha Excel com abas `penaltis` e `resumo_competicoes`. |
| `data/penaltis_statsbomb_raw.json` | Recorte bruto dos eventos `Shot` (pênalti) e `Goal Keeper` relacionados. |
| `data/README.md` | Dicionário completo de colunas e resumo estatístico da base. |
| `.nojekyll` | Arquivo vazio necessário para o GitHub Pages servir o `index.html` sem processamento Jekyll. |

---

## 3. Decisões de Design e Regras Fechadas (Não Regredir)

Ao pedir alterações para uma IA, preserve estas decisões já alinhadas pelo grupo:

1. **Perspectiva espacial do gol:** todas as grades `3 × 3`, tabelas e textos seguem a **visão do batedor (como na TV)** — `Esquerda` = canto esquerdo da tela, `Direita` = canto direito da tela — porque facilita a leitura visual durante a apresentação.
2. **Perspectiva da decisão (lógica e cores):** embora o gol seja desenhado na visão da TV, **toda a lógica de otimização é para o goleiro**:
   - Os números nas grades principais indicam a **chance do goleiro evitar o gol** (`Evitar gol = 1 − P(gol) = Defesa direta + Fora/trave`).
   - Cores: **verde** = maior chance de evitar o gol (melhor para o goleiro); **vermelho** = menor chance.
3. **Interface limpa e identidade visual UFABC (sem marcas de roteiro/tempo):**
   - **Identidade visual final aprovada:** paleta minimalista oficial da **UFABC** no template geral (Verde `#005A3C` + detalhe de topo em Amarelo `#FFD300` + fundo neutro `#F4F7F5`) e logotipo oficial embutido no cabeçalho (`Engenharia de Gestão · UFABC`). As cores do gol (gradiente vermelho → verde e seleção azul) devem permanecer intactas.
   - **Não** exibir selos ou textos de tempo (ex.: `10 min`, `~1,5 min`, `Etapa X de 5`) nem "dicas de fala" na interface.
4. **Estrutura das 7 abas (equilíbrio para apresentação de ~10 min):**
   - `1. Cenário e Problema`: abertura contextualizada + **4 KPIs** (`Base Real`, `Tempo de Voo da Bola`, `Viés de Ação`, `Tendência do Pé Dominante`), cada um com a linha explícita **`No projeto:`** explicando como entra no trabalho + 2 cards elaborados (`A Problemática do Goleiro` e `Objetivo e Valor da Solução`) + 3 pilares (`Por que Teoria dos Jogos + Programação Linear?`).
   - `2. O Modelo`: fluxo em 3 passos, **3 equações consolidadas + 1 tabela única de legenda das variáveis** (`i/j`, `fᵢ`, `a(i,j)`, `sᵢ`, `bᵢ`, `yⱼ`, `w`), exemplo `2 × 2` resolvido à mão e `<details>` com a álgebra + 3 testes manuais (Calculadora, Indiferença e Excel Solver).
   - `3. Simulador e Resultados`: barra única de **5 filtros** no topo (`Batedor`, `Pé dominante`, `Seu goleiro`, `Competição`, `Situação`) alimentando automaticamente 3 sub-abas (`A. Previsibilidade`, `B. Teoria dos Jogos (PL)` com matriz `9 × 9` expansível, `C. Raio-X Histórico`).
   - `4. Análise Crítica`: validação 5-fold CV, consistência/premissas da matriz e 4 cards curtos de limitações.
   - `5. Aprendizados`: 4 cards para Engenharia de Gestão + referências bibliográficas em `<details>`.
   - `🎮 Jogo de Pênaltis`: simulação estocástica de cobranças onde o usuário escolhe batedor, pé dominante, goleiro e modo do algoritmo aleatório do batedor (`suav` suavizado com `k = 5` ou `puro` com frequências empíricas exatas), posiciona o goleiro (`🧤`) no gol (com ou sem exibição das probabilidades calculadas), simula 1 cobrança (`⚽ Cobrar Pênalti!`), sorteia pela estratégia mista ótima (`🤖 Defender pela PL`) ou executa 100 chutes (`📊 Simular 100 chutes`), acompanhando placar acumulado e log dos últimos 20 chutes.
   - `Base (628)`: tabela filtrável por competição, resultado e pé dominante.

---

## 4. Resumo Matemático e Invariantes de Validação

- **Regressão Logística L2 (5-fold CV estratificada, `random_state=42`):**
  - Melhor hiperparâmetro encontrado: `C = 0.2`
  - Métricas: `logloss_modelo = 0.5765` (vs. chute ingênuo `0.5855`), `brier_modelo = 0.1946` (vs. `0.1981`), `auc = 0.591`.
  - Taxa global na base (`n = 628`): `72,77%` de gol (`27,23%` de evitar gol; `18,15%` de defesa direta).
- **Previsibilidade pelo pé dominante (`lado_batedor`):**
  - Destros (`493` chutes): **56,2%** à Esquerda do gol, `8,3%` Centro, `35,5%` Direita.
  - Canhotos (`135` chutes): **51,1%** à Direita do gol, `17,8%` Centro, `31,1%` Esquerda.
  - Batedores individuais são suavizados com peso `k = 5` em direção à distribuição média do mesmo pé dominante (`bᵢ = (contagem_i + 5·base_pe_i) / (n + 5)`).
- **Viés de Ação (*Action Bias*, Bar-Eli et al., 2007):**
  - Nos `571` chutes na direção do gol na base, goleiros mergulharam em **85,3%** e ficaram em pé em **14,7%**.
- **Invariante obrigatório da Programação Linear:**
  - `scripts/gerar_simulador_goleiro.py` resolve o primal do goleiro e o dual do batedor via `scipy.optimize.linprog` e compara com o algoritmo Simplex (regra de Bland) usado no navegador (`index.html`).
  - Se a diferença máxima exceder `0,01` ponto percentual, o script aborta com erro. (Estado atual: diferença `0.00000 pp` no Python e `< 0.005 pp` no JS por arredondamento de 4 casas).

---

## 5. Como Rodar, Editar e Republicar em Outro Computador

### Pré-requisitos (Python 3.10+)
```bash
pip install pandas numpy scipy scikit-learn openpyxl requests
```

### Fluxo padrão de edição
1. Edite `scripts/gerar_simulador_goleiro.py` (nunca apenas o `index.html`).
2. Regere o simulador e valide os cálculos:
   ```bash
   python scripts/gerar_simulador_goleiro.py
   ```
3. Para testar localmente no navegador:
   ```bash
   python -m http.server 5500
   ```
   Abra `http://localhost:5500/index.html`.
4. Para publicar as alterações no GitHub Pages:
   ```bash
   git add scripts/gerar_simulador_goleiro.py index.html
   git commit -m "feat: descreva sua alteracao"
   git push origin main
   ```
   Em ~30–60 segundos o link `https://fealvesz2.github.io/po-aplicada-trabalho/` é atualizado automaticamente.

*(Só execute `python scripts/coletar_dados_statsbomb.py` se precisar baixar os dados novamente da StatsBomb — demora alguns minutos porque varre 1.309 partidas).*

---

## 6. Prompt Pronto para Usar com Outra IA

Copie e cole o texto abaixo ao abrir este projeto em outra ferramenta de IA:

> Leia o arquivo `HANDOFF_IA.md` antes de fazer qualquer alteração. Este é um projeto de Pesquisa Operacional Aplicada (Teoria dos Jogos + Programação Linear) focado na decisão e previsibilidade para **goleiros** em cobranças de pênaltis, com o gol exibido na **visão do batedor (como na TV)**. A fonte da verdade é `scripts/gerar_simulador_goleiro.py`, que gera `index.html`. Preserve as regras de design descritas no handoff, execute `python scripts/gerar_simulador_goleiro.py` após qualquer edição para validar a regressão e a paridade da PL, e só então me diga o que foi alterado. Meu pedido agora é: **[DESCREVA AQUI A MUDANÇA QUE VOCÊ QUER FAZER]**.
