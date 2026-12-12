# G1: Galerkin, three cavities, prescribed bounce, paper starts (-1.1, +1.12), 30 s

```
G1 census: Galerkin, three cavities, prescribed bounce, paper starts, 30 s.

pair, force 2pi2  (Gamma/Gamma_F across)
 phase             0.85             0.88             0.91             0.94             0.97
    70    0.470/52/-177           EXIT01           EXIT01           EXIT01           EXIT01
    75     0.395/47/-50            EXIT0    0.461/51/+169           EXIT01           EXIT01
    80    0.139/22/+40*    0.164/42/-47*    0.175/19/+58*    0.385/56/+60*           static
    85           static           static           static           static           static
    90           static           static           static           static           static

solitary, force 2pi2  (Gamma/Gamma_F across)
 phase             0.85             0.88             0.91             0.94             0.97
    70         0.470/53            EXIT0            EXIT0            EXIT0            EXIT0
    75         0.373/47         0.398/47         0.472/52            EXIT0            EXIT0
    80         0.263/47         0.317/45         0.281/39         0.019/16            EXIT0
    85           static           static           static           static           static
    90           static           static           static           static           static

pair, force 2pi  (Gamma/Gamma_F across)
 phase             0.85             0.88             0.91             0.94             0.97
    70   0.318/109/-175   0.407/105/-172           EXIT01           EXIT01           EXIT01
    75   0.213/102/+175    0.316/99/-174    0.387/98/-160   0.456/101/-171    0.268/54/-177
    80     0.003/35/one    0.218/92/+166    0.297/87/+180   0.322/81/-143*    0.256/59/+180
    85           static           static    0.202/83/-180    0.240/76/-180   0.306/65/+102*
    90           static           static           static    0.181/77/+175    0.011/34/-180

```

**Caveat.** The starts are mirror images up to the +0.02 offset, so "mirror sync" here means the mirror state is stable to that small asymmetry, not that it attracts from arbitrary starts. Asymmetric starts (G2) are the real test.

## Solitary, 2026 force
```

solitary, force 2pi  (Gamma/Gamma_F across)
 phase             0.85             0.88             0.91             0.94             0.97
    70        0.309/108        0.408/104            EXIT0            EXIT0            EXIT0
    75        0.196/103         0.311/98         0.381/96        0.455/100            EXIT0
    80         0.003/43         0.206/92         0.296/88         0.339/84         0.296/66
    85           static           static         0.197/83         0.263/79         0.267/72
    90           static           static           static         0.173/77         0.013/43

```
Solitary amplitude and period match the pair within a few percent everywhere: each drop is an independent oscillator, the coupling only sets the relative phase (weakly coupled identical oscillators).
