# Testbench del Spikcore (GF180, SSCS Chipathon 2025) con el Analog Discovery 3

Reproduce en hardware los testbenches del repositorio
[Mosbious_2025_Spikcore](https://github.com/RoyceRichmond/Mosbious_2025_Spikcore) usando el AD3:
los DAC (W1/W2) generan los estímulos, los canales del osciloscopio y el analizador lógico miden,
la E/S digital programa la matriz de conmutación (EN/CLK/DATA) y, por I2C, un DAC de polarización.
Cada medición se grafica junto a la simulación ngspice del testbench original.

```
python run.py list                 # experimentos
python run.py all --mock           # todo con el gemelo del banco (sin hardware)
python run.py ah_tuning            # con el AD3
```

## 1. Qué testbench del repo se replica y cómo

| Testbench del repo | Experimento | Estímulo en el AD3 | Qué se mide |
|---|---|---|---|
| `switch_matrix/.../tb_swmatrix_24_by_10` | `swmatrix` | 250 bits por EN/CLK/DATA; W2 cuadrada en VIN_S0 | transferencia VIN_S0→VIN_S1 por cada uno de los 10 buses + aislamiento |
| `tb_core_analogs/tb_AH_neuron` | `ah_neuron` | W1 → R_inj: PULSE 1 nA, 1 µs / 5 µs; VAH_bias 0.49 V (DAC) | VOUT (osciloscopio), spikes, frecuencia |
| *(no existe; hace falta)* | `ah_tuning` | W1 DC → R_inj, barrido de I y de VAH_bias | curva f(I) |
| `tb_top/top.sch`, `tb_AH_neuron_arr` | `ah_array` | W1 → R_inj de cada neurona (1.0/1.1/0.9/0.95 nA) | todas las salidas con el analizador lógico + 2 en osciloscopio |
| `tb_core_analogs/tb_synapse` | `synapse` | W2 en VIN_S0: PULSE 0→V_S (1.3…3.3 V), 0.5 µs / 5 µs; V_EX=3.3, V_INH=0 | I(t) en VOUT_S0 con 25 kΩ a 1.65 V, pico y **carga por pulso**; exc e inh (bit v_ctrl) |
| *(caracterización)* | `synapse_bias` | VIN_S0 fijo en 3.3 V, barrido de V_EX / V_INH | I_out DC vs bias |
| `tb_core_analogs/tb_neuron_synapse` | `network` | W2: spikes 3.3 V, 0.5 µs / 15 µs; matriz: S0→N0, S1→N1→S2→N2 | trenes de spikes de N0..N2, barrido de V_EX |
| `tb_core_analogs/tb_LIF_comp` | `lif`, `lif_tuning` | W1 → R_inj (100 MΩ): escalón de 10 nA a los 2 µs | VOUT_LIF |

No se replican porque no hay acceso desde los pines: `tb_ota_*`, `tb_phaseUpulse*`, `tb_nvdiv`
(bloques internos del LIF), `tb_schmitt_trigger` y `tb_TG_bootstrapped` (se prueban indirectamente al
programar la matriz), `tb_synapse_pc` (compara dos esquemas en simulación; en el chip solo está uno),
`tb_LIF_ring` (no está en la versión enviada al padframe).

Notas sobre el repo: en `tb_AH_neuron_arr` y `tb_neuron_synapse` el símbolo `AH_neuron_arr` quedó
desconectado (cambió el símbolo después de dibujar el tb). `spice/make_references.py` simula la
intención de esos testbenches.

## 2. Lo que cambia en silicio: pads y placa (resultados de simulación)

Antes de escribir el testbench simulé (ngspice + gf180mcu typical) las celdas del repo con el pad
analógico extraído del chipathon (`gf180mcu_fd_io__asig_5p0_extracted`). Cada pad agrega
**≈2.2 pF y ≈0.53 nS de fuga** (≈0.5 nA/V), más la pista y el conector. En el chip todos los nodos de
neuronas y sinapsis están en un pad, así que esto cambia el comportamiento:

- **Neurona AH:** la fuga del pad sube el umbral de disparo a ≈0.7–0.9 nA. El estímulo literal del tb
  (pulsos de 1 nA al 20 % = 0.2 nA promedio) **no dispara** con pads. Escalado ×6 sí dispara.
  El límite superior lo fija `VAH_bias`, porque I_reset ≈ 0.61 nA a 0.49 V y se multiplica por e cada ~40 mV:
  - 0.49 V → ventana 0.87–1.2 nA
  - 0.55 V → hasta ≈2.9 nA, ≈5.5 kHz
  - 0.60 V → hasta ≈7 nA, ≈15 kHz

  Por encima del límite superior la salida queda pegada en alto.
  → usa `ah_tuning` primero, y `--set i_scale=… v_bias=…` en `ah_neuron`.
- **Nunca pongas una punta en I_IN ni en VIN_LIF:** el AD3 tiene 1 MΩ ∥ 24 pF por canal. Los 1.3 µA
  que se lleva la punta apagan la neurona. Para ver la membrana hace falta un buffer de fA (LMP7721, ADA4530).
- **LIF_comp:** solo con los pads funciona: un spike cada ≈190 µs a 10 nA (38 µs sin pad).
  - Con +5 pF de placa en VIN_LIF y VOUT_LIF el reset no alcanza a descargar el nodo y **queda trabado
    en la fase de disparo**.
  - Con +5 pF solo en VOUT_LIF (la salida es un multiplexor de compuertas de transmisión) **conmuta de
    forma anómala** a decenas de kHz.

  Pon la R_inj pegada al pin y lee VOUT_LIF a través de un seguidor de baja capacitancia, nunca con la
  punta directa (24 pF). La salida reposa en v_ref ≈ 1.65 V y cada spike sube a ≈2.6 V por ~2 µs:
  el umbral de detección es 2.1 V.
- **Sinapsis:** con V_EX = 3.3 V entrega ±55 µA en el tb (limitada por compliance con 25 kΩ). La
  capacitancia de pad + placa + punta (≈31 pF) hace τ ≈ 0.8 µs: los pulsos de 0.5 µs se ven suavizados.
  Por eso la métrica principal es la carga por pulso. Con V_EX alto la carga además crece con esa C.
- **Red:** cada nodo de la red tiene 2 pads. Con V_EX = 0.37 V (el del tb) N0/N1 casi no disparan; con
  0.40–0.42 V disparan a 11–13 kHz y desde ≈0.47 V se saturan. `network` barre V_EX.

Los CSV de `references/` contienen estas simulaciones (sin pads = tb del repo; *_board = con pads + placa).

## 3. Conexiones

```
  AD3                                     PCB                                     Spikcore
  V+ ───────────────────────────────────────────────────────────────────────── VDD3V3 (y VDD_AH)
  GND ──────────────────────────────────────────────────────────────────────── VSS
  W1 ──┬── R_inj 470 MΩ ── J ─────────────────────────────────────────────── I_IN0..3   (corriente)
       └── R_inj 100 MΩ ── J ─── (pegada al pin) ──────────────────────────── VIN_LIF
  W2 ─────────────────── J ──────────────────────────────────────────────── VIN_S0     (spikes de V)
  1+ ◄────────────────────────── VOUT_k ── 250 kΩ a GND ─────────────────── VOUT_0..3
  1+ ◄──────── seguidor (op-amp de baja Cin, pegado al pin) ◄──────────────── VOUT_LIF
  2+ ◄────────────────────────── VOUT_Sk ─ 50 kΩ a VDD ┐ (= 25 kΩ a 1.65 V) ─ VOUT_S0..2
                                           50 kΩ a GND ┘  con puente J
  DIO0 EN, DIO1 CLK, DIO2 DATA ────────────────────────────────────────────── EN, CLK, DATA (matriz)
  DIO8..12 ◄── VOUT_0..3, VOUT_LIF   (analizador lógico)
  DIO14 SCL, DIO15 SDA ── MCP4728 (pull-ups 4.7 kΩ a 3.3 V, LDAC a GND)
                          A → VAH_bias, B → V_EX, C → V_INH
```

- **R_inj (W1 → I_IN):** el "cero" de corriente es V_W1 = V_mem ≈ 1.28 V, no 0 V. Con 470 MΩ y
  W1 ≤ 5 V se llega a ≈7.9 nA con resolución de ≈1 pA. Como W1 maneja la resistencia y no el pin,
  su límite es −1…5 V. Para corriente exacta puedes declarar un VCCS (`"type": "vccs"`).
- **Polarizaciones:** VAH_bias, V_EX y V_INH necesitan 3 niveles DC además de los dos AWG. Lo más
  cómodo es un MCP4728 por I2C desde el AD3. También se aceptan `awg` (W2 en DC), `fixed` (trimmer: el
  testbench te pide ajustarlo) o `supply` / `gnd`.
- **Puentes (J):** cada experimento te dice cuáles cerrar o abrir. Por ejemplo, `network` necesita
  abiertas las R_inj y las cargas de VOUT_S, para que la corriente de la sinapsis vaya a la neurona.
- **Lógica:** el AD3 saca 3.3 V LVCMOS. Si el anillo de pads digitales (DVDD) va a 5 V, revisa
  el VIH de las entradas (o usa DVDD = 3.3 V / un traductor de nivel).

## 4. La matriz de conmutación

Del netlist del top (`designs/klayout/layout_top_level/top_level.spice`):

```
DATA ─► [fila 1: FF1..FF10] ─► [fila 2] ─► … ─► [fila 24] ─► [Q1..Q10]
         PIN[1]↔BUS[1..10]                       PIN[24]     Q6..Q1 = v_ctrl de S0..S5
```

- 24 pines × 10 buses + 10 bits de control = 250 flip-flops (latches maestro-esclavo con reloj no traslapado).
- Con `EN = 0` se puede desplazar y todas las compuertas de transmisión están abiertas. Con `EN = 1` se
  aplican las conexiones y se congela el registro.
- `v_ctrl` no depende de EN: 0 = excitatoria (fuente), 1 = inhibitoria (sumidero).
- Dos pines en el mismo bus quedan unidos dentro del chip. Así se arma la red sin cables.

```python
from spikcore import SwitchMatrixConfig
cfg = SwitchMatrixConfig()
cfg.net("S0 -> N0", "VOUT_S0", "I_IN0")
cfg.synapse(0, "exc")
cfg.to_csv("mi_red.csv")                       # mismo formato que data_swmatrix*.csv del repo
cfg.to_ngspice_sources("mi_red", tbit=1e-6)    # d_source para simular la misma programación
```

**Verifica el orden de PIN[1..24]** contra la versión que se fabricó. El README del padframe menciona
una fila con la TG bootstrapped (`CLK_TG`) y PIN11/PIN12 están libres en el top del repo. Ajusta
`chip.swmatrix_pins` en tu board.json. El experimento `swmatrix` sirve para confirmarlo en el chip.

## 5. Uso

1. Instala Digilent WaveForms y `pip install -r requirements.txt`. Cierra WaveForms antes de correr.
2. Copia `board_example.json`, ajústalo a tu PCB y pásalo con `--board mi_placa.json`.
3. Orden sugerido: `swmatrix` → `ah_tuning` → `ah_neuron` → `synapse` → `synapse_bias` → `network` → `lif`.

```
python run.py ah_neuron --board mi_placa.json --set i_scale=6 v_bias=0.55
python run.py synapse --set "vs_list=[1.3,3.3]" n_avg=64
python run.py network --set "v_ex_list=[0.38,0.40,0.42]"
python run.py show-config synapse          # parámetros disponibles
```

- **Confirmaciones:** el programa te pide confirmar cuándo mover puntas o puentes. `--yes` lo omite.
- **Resultados:** cada corrida deja `results/<fecha>_<experimento>/` con `run.json` (placa + parámetros),
  los datos (`.npz` / `.csv` / `.json`) y las gráficas.
- **Seguridad:** todo voltaje que llega a un pin se valida contra `chip.v_pin_min/max`. Al salir se apagan
  primero las señales y después VDD.

## 6. El gemelo del banco (`--mock`)

`twin.py` simula la placa y el chip con la misma interfaz que el AD3, así que el código de los experimentos,
la programación de la matriz (bit a bit, por EN/CLK/DATA), el I2C del DAC y las capturas pasan exactamente
por el mismo camino que en hardware. Está calibrado con las simulaciones ngspice de las celdas:

- **Neurona AH:** umbral 1.28 V, 106 fC por transición, I_reset(VAH_bias) en tabla. Reproduce la curva f(I)
  con pads de ngspice dentro de ~10 %.
- **Sinapsis:** tablas I(v_in, V_EX/V_INH) con compliance.
- **LIF:** integración con bloqueo si la C de placa en VIN_LIF es > 3 pF.
- **Placa:** pads, cargas y carga de las puntas del osciloscopio.

Es un modelo de comportamiento, no SPICE: sirve para ensayar el flujo y saber qué esperar.

## 7. Referencias de simulación

`spice/make_references.py` regenera todos los CSV de `references/` con ngspice. Por ejemplo, en el
docker del chipathon:

```
python spice/make_references.py --pdk $PDK_ROOT/gf180mcuD
```

`spice/spikcore_cells.spice` contiene los subcircuitos (AH_neuron, synapse, LIF_comp) extraídos con
xschem de los esquemáticos del repo.

## 8. Archivos

| Archivo | Contenido |
|---|---|
| `run.py` | CLI |
| `experiments.py` | un experimento por testbench |
| `spikcore.py` | pines, matriz de conmutación, bitstream, protocolo, modelo de la cadena |
| `board.py` | descripción de la placa, conversiones V↔I, fuentes de polarización (MCP4728) |
| `ad3.py` | driver del AD3 (fuentes, AWG DC / pulsos tipo SPICE / arbitraria, osciloscopio single/record, analizador lógico, captura mixta, DIO, I2C) |
| `twin.py` | gemelo del banco |
| `analysis.py` | spikes, frecuencias, carga por pulso |
| `references/` | simulaciones de referencia (+ `.txt` con la descripción de cada una) |
| `spice/` | generador de referencias y celdas del chip |

## 9. Supuestos a verificar con tu placa

- Pines con bonding: los 22 del README del repo (pines 34–55 del padframe). Las neuronas 0–3, las sinapsis 0–2
  y el LIF_comp tienen pad. El README lista el pin 35 como `VDD_AH`, mientras que en el esquemático las AH usan
  `VAH_bias` como polarización. Confirma qué pad es cuál.
- No vi EN/CLK/DATA en esa lista de 22 pines (sí `CLK_TG`). Si la matriz no se puede programar desde
  afuera, pon `"swmatrix": {"available": false}` y la red se arma con puentes en la placa.
- `v_rew` del LIF_comp está atado a VSS en el top del repo.
- Las cifras de la sección 2 son simulación típica con un modelo reducido del pad. La fuga real del ESD
  en silicio puede ser menor, y por eso los experimentos barren corriente y polarización en lugar de
  asumirlas.
