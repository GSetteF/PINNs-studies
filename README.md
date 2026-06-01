# PINNs — Physics-Informed Neural Networks for Burgers' Equation

Framework experimental modular para treinamento e avaliação de PINNs aplicadas à equação de Burgers viscosa.

---

## Estrutura do Projeto

```
project/
│
├── analytical/
│   ├── numerical_solution.py
│   └── spectral_solution.py
│
├── evaluation/
│   ├── metrics.py
│   ├── evaluate_model.py
│   └── error_plots.py
│
├── experiments/
│   ├── run_adam.py
│   ├── run_lbfgs.py
│   └── run_hybrid.py
│
├── models/
│   └── pinn.py
│
├── training/
│   ├── compute_gradient_norm.py
│   ├── train_epoch.py
│   ├── train_adam.py
│   ├── train_lbfgs.py
│   └── train_hybrid.py
│
├── visualization/
│   ├── plot_losses.py
│   └── generate_all_plots.py
│
├── results/
│
└── train.py
```

---

## Lógica de Execução

O pipeline segue 4 etapas encadeadas:

```
Entrada (experimento)
    → Treinamento (train_*.py → train_epoch.py)
        → Avaliação (evaluate_model.py)
            → Saída (generate_all_plots.py + metrics.txt)
```

### Etapa 1 — Entrada

Escolha o experimento a executar:

| Arquivo | Otimizador | Resultados em |
|---|---|---|
| `train.py` | Adam (padrão) | `results/` |
| `experiments/run_adam.py` | Adam | `results/adam/` |
| `experiments/run_lbfgs.py` | LBFGS | `results/lbfgs/` |
| `experiments/run_hybrid.py` | Adam → LBFGS | `results/hybrid/` |

### Etapa 2 — Treinamento

Cada experimento chama seu módulo de treino correspondente, que por sua vez delega para `train_epoch.py`:

```
train_adam.py
train_lbfgs.py      →  train_epoch.py  →  histórico de losses
train_hybrid.py
```

`train_epoch.py` encapsula o ciclo completo de uma época: amostragem de pontos, cálculo da loss (PDE + IC + BC), backpropagation e atualização dos pesos.

`train_hybrid.py` encadeia Adam seguido de LBFGS, concatenando os históricos de ambas as fases.

### Etapa 3 — Avaliação

Após o treino, todo experimento:

1. Gera a solução de referência via `burgers_spectral_solution`
2. Avalia o modelo com `evaluate_model`, obtendo predições, erro absoluto e métricas quantitativas (MAE, MSE, Relative L2)

### Etapa 4 — Saída

`generate_all_plots` salva todos os gráficos no diretório do experimento. As métricas são registradas em `metrics.txt` no mesmo diretório.

---

## Como Executar

Execução padrão:

```bash
python train.py
```

Executar um experimento específico:

```bash
python experiments/run_adam.py
python experiments/run_lbfgs.py
python experiments/run_hybrid.py
```

---

## Módulos Compartilhados

`train_epoch.py` e `generate_all_plots.py` são compartilhados por todos os experimentos. Nenhuma lógica é duplicada entre eles.

| Módulo | Responsabilidade |
|---|---|
| `train_epoch.py` | executa uma época |
| `compute_gradient_norm.py` | calcula a norma do gradiente |
| `generate_all_plots.py` | centraliza todas as visualizações |
| `evaluate_model.py` | avaliação quantitativa |
| `burgers_spectral_solution` | solução de referência espectral |

---

## Resultados Gerados

Cada experimento produz em seu diretório de resultados:

- `model.pt` — pesos do modelo treinado
- `metrics.txt` — MAE, MSE, Relative L2 e tempo de treino
- `losses.png` — curvas de loss (Total, PDE, IC, BC)
- `plot_solution.png` — solução predita
- `plot_3d_solution.png` — visualização 3D
- `plot_slices.png` — cortes temporais
- `plot_residual.png` — resíduo da PDE
- `gradient_norms.png` — norma do gradiente ao longo do treino
- `plot_error_heatmap.png` — mapa de erro absoluto
- `plot_temporal_error.png` — erro ao longo do tempo
- `plot_spatial_error.png` — erro ao longo do espaço
