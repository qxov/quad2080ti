# Strata рядом с DACAN: сборка, запуск, сравнение

Всё новое лежит в `~/projects/quad2080ti/tirex999/STRATA/`. `DACAN/` и `DACAN-data/` не
изменены ни на байт: Strata читает модели DACAN только на чтение.

| Что | Где |
| --- | --- |
| движок (собран здесь) | `STRATA/build-sm75/strata` — `strata 0.1.70`, CUDA 12.4, `sm_75`, хост-символы сохранены |
| команда сборки | `STRATA/build-engine.sh` (nvcc 12.4 + `g++-13`, inkling выключен) |
| python-окружение сервера | `STRATA/terminal/.venv` (pinned `terminal/requirements.txt`) |
| конфиг запуска | `STRATA/terminal/strata-swift-nvfp4.json` — порт **8081** |
| запуск / останов | `STRATA/start.sh` (аналог DACAN) / `STRATA/run-swift-nvfp4.sh` / `STRATA/stop-strata.sh` |
| разгон CPU для хост-потока | `STRATA/boost-cpu.sh` (он же, что у DACAN, `--engine` — `chrt` на host-поток) |
| замеры | `STRATA/compare/ab_bench.py`, `STRATA/compare/thread_cpu.py` |

## 1. Почему сравнение корректно: те же веса, тот же промпт

| Файл | DACAN | Strata |
| --- | --- | --- |
| pack (NVFP4-эксперты + dense) | `DACAN-data/packs/dacan-nvfp4` | `STRATA-data/packs/strata-nvfp4` (см. ниже) |
| dense-веса + PLE-таблица | `Swift-1.5-Qwen3.8-Flash-Next-dense-Q8_0.gguf` | тот же файл (`--native`/`--ple-gguf`) |
| dense.bin (пул dense-слоёв) | `DACAN-data/packs/dacan-nvfp4/dense.bin` | hardlink на тот же файл (одни байты) |
| index.txt / tokenizer | `DACAN-data/packs/dacan-nvfp4/{index.txt,tokenizer}` | скопированы из того же каталога (одинаковые) |
| NVFP4 experts.bin (68 GB) | `DACAN-data/models/dacan-nvfp4/...-NVFP4-experts.bin` | **repack** того же файла в `compare/convert_experts.py` (см. ниже) |
| MTP draft layer | `DACAN-data/mtp/rt` | тот же каталог |
| expert-profile.bin | `DACAN/data/expert-profile.bin` | `STRATA/terminal/data/expert-profile.bin`, md5 совпадает (`ff1bc654…`) |
| tokenizer + `chat_template.jinja` | `DACAN-data/packs/dacan-nvfp4/tokenizer` | скопирован: шаблон `<tokenizer>/chat_template.jinja` одинаковый → одинаковая сборка промпта |

Движки: DACAN `0.1.42` (закрытый форк Strata) против Strata main `0.1.70`.

**Почему pack Strata не тот же каталог, а отдельный.** Веса идентичны, но *физическая
раскладка* `experts.bin` в DACAN-паке и в том, что ждёт Strata 0.1.70, различается:

| | DACAN-паке (что читает `engine/dacan`) | Strata 0.1.70 (что ждёт `build-sm75/strata`) |
| --- | --- | --- |
| внутри слоя (512 экспертов) | `[gate 512×921600][up 512×921600][down 512×921600][скейлы 6144B = sg(512 f32)\|su(512 f32)\|sd(512 f32)]` | по-экспертно: `[gate 921600][up 921600][down 921600][sg f32][su f32][sd f32][0 f32]` (2764816 B), шаги 2764816 |
| `native_experts.txt` | v4, 12 колонок (с `gate/up/down_scale_off`) — новый парсер **отвергает** лишние колонки | v3, 5 колонок `L 40 40 <offset> 2764816` |

`compare/convert_experts.py` делает чистое перемещение байтов (без ре-квантизации):
921600-байтные NVFP4-чанки каждого эксперта копируются как есть, а его три F32
`weight_scale_2` записываются в 16-байтный хвост эксперта (4-й F32 = 0, как пишет
`tools/iq_pack.py`). Проверено по байтам (`--verify`): чанки gate/up/down и скейлы на
(L0e0, L0e1, L7e256, L47e511) совпадают с исходником, и модель даёт осмысленный ответ
(§8). Итог: `STRATA-data/packs/strata-nvfp4/experts.bin` = 67948118016 B, те же веса.

## 2. Флаги один-к-одному

Конфиг Strata повторяет `dacan-dacan-nvfp4.json` дословно: `--pack --native --ple-gguf
--expert-profile --expert-cache auto --prefill auto --spec 4 --mtp --max-context 262144
--kv int8 --kv-resident 32768 --spec-min-p 0.5 --pool-workers 28 --adapt-every 1
--adapt-swaps 160 --adapt-decay 0.97`, у сервера — `--layer-split auto` и
`CUDA_VISIBLE_DEVICES=0,3,2,1` (оба сервера ставят CVD из `"gpu"`, порядок карт сохраняется:
одинаковые карты Strata не переупорядочивает; на всякий случай можно добавить
`"gpu_order": "as_given"`).

Сверх списка в конфиге стоят ровно два пункта — оба ради равенства условий, потому что
сервер Strata навешивает их сам, а у DACAN их в командной строке движка нет:

| Что | Зачем |
| --- | --- |
| `--conversation-cache-mib 0` | у DACAN `conversation_cache_mib: 0` (кэш припаркованных разговоров выключен); сервер Strata по умолчанию дал бы под него 127 GB RAM и менял бы поведение между запросами |
| `"drafting": "mtp"` | сервер Strata на «подходящих» моделях сам переключает драфтер на DFlash2 (`--draft dflash2 --draft-conf …`); имя `swift-…-nvfp4-…` у него в исключениях, но прописано явно, чтобы точно остался MTP как у DACAN |

## 3. Чем движки различаются (это и надо учитывать при чтении цифр)

| | DACAN 0.1.42 | Strata 0.1.70 (этот билд) |
| --- | --- | --- |
| CUDA | 13.0 (lib из venv) | 12.4 (системная, cublas 12) |
| `--numa`, `--threads N`, `--threads-smt` | есть | **нет** (у Strata env `STRATA_NUMA_ARENA=1`, см. `docs/NVIDIA_V100.md`) |
| `--conversation-cache-expire-min` | есть | нет |
| `--pool-cores LIST`, `--prefill-pipe`, `--ram-keep-gib`, `--draft*` | нет | есть |
| env-префикс | `DACAN_*` | `STRATA_*` |

Оба текущих запуска DACAN работают **без** `--numa` (только `DACAN_NUMA_ARENA_FIRST=1`), то
есть Strata в конфигурации «как у DACAN» — это запуск без NUMA-раскладки, как и сейчас.
(В раннем логе DACAN гоняли с `--numa`: `groups (threads: 14, 14; host 0)`, строки 2388-2394.)

Из фич, специфичных для NVFP4 на Turing: `docs/NVFP4.md` — на RTX 20-40 NVFP4 в prefill на
1.35-1.6x медленнее i-quant'ов (скейлы применяются в FP32 после каждого int8-шага), CPU-ряды
NVFP4 на Xeon E5 v4 идут по AVX2-пути (AVX-512 нет).

## 4. Как запускать

```sh
cd ~/projects/quad2080ti/tirex999/STRATA
sudo ./boost-cpu.sh                       # governor=performance, RAPL 180 W (после перезагрузки заново)

# VRAM у нас одна на всех: движки не влезают вчетверо одновременно
pkill -f 'serve/server.py.*dacan-dacan-nvfp4'      # остановить DACAN
./start.sh            # как DACAN: --gpu 0,3,2,1 --host 0.0.0.0 --port 8081; лог: terminal/strata-swift-nvfp4.log
# (то же самое без явных --gpu/--host/--port: ./run-swift-nvfp4.sh)
# конфиг уже содержит --pipeline-windows 2 (см. §9): decode ~91 tok/s вместо 68
# sudo ./boost-cpu.sh --engine            # RT-приоритет хост-потоку (когда движок поднялся)

# обратно к DACAN:
./stop-strata.sh
cd ../DACAN && ./start.sh
```

Стартовые строки — сверить с `DACAN/dacan-dacan-nvfp4.log` (лог DACAN — эталон). Фактические
значения Strata 0.1.70 (запуск 2026-12-02, `terminal/strata-swift-nvfp4.log`):

```
layer split: CUDA0 0-8, CUDA1(GPU3) 9-21, CUDA2(GPU2) 22-34, CUDA3(GPU1) 35-47 + head
expert cache auto: 19.31 GiB free, 700 MiB reserved -> 4608 slots (11.87 GiB)
   (per-GPU: CUDA1 6656, CUDA2 6656, CUDA3 6496; pre-filled 4608 from the profile)
28 pool workers on logical processors 1..27, the host thread on 0 (draining too) (--host-core first)
KV streaming: 32768 of 262144 cells per QSA layer in VRAM
prompt chunk auto: 8192 tokens, a 96-slot ring
PCIe share: start 0.10 from 28 pool workers (assumed 65 GB/s) and the 12.1 GB/s link (was 0.15)
```

**Разночтения с DACAN при одинаковых флагах** (оба `--expert-cache auto`, `--layer-split auto`) —
это не «не яблочко», а то, что форк и main считают `auto` по-разному; держать в виду при чтении §8:

| Параметр (idle `/metrics`) | DACAN 0.1.42 | Strata 0.1.70 |
| --- | --- | --- |
| layer split (слоёв на карту 0,3,2,1) | 12 / 12 / 12 / 12 (`K=12,24,36`) | 9 / 13 / 13 / 13 |
| `expert_slots_primary` (резидентных из профиля) | 5898 | 4608 |
| `expert_cache_primary_mib` | 15552 | 12151 |
| `expert_slots` (всего) | 23557 | 24416 |
| `vram_free_mib` (idle) | 470 | 3874 |
| `pcie_frac` (idle) | 0.33 | 0.10 |
| `arena_mib` / `pool_workers` / `kv` / `context` | 64800 / 28 / int8 / 262144 | те же |

Т.е. DACAN агрессивно забивает VRAM (5898 резидентных экспертов, 470 MiB свободно), а Strata
оставляет запас (4608, 3874 MiB свободно) и берёт чуть иную раскладку слоёв.

## 5. Что мерить

1. `GET :8080/metrics` и `GET :8081/metrics` — у обоих движков одинаковые поля:
   `engine`: `expert_slots`, `arena_mib`, `pool_workers`, `pcie_frac`, `spec`, `vram_free_mib`;
   `requests[]`: `prompt_ms`, `decode_ms`, `decode_tok_s`, `hit_rate`, `pcie_share`,
   `drafts_offered/drafts_accepted`. Текущая база DACAN на 144k контекста: **66 tok/s decode**,
   hit rate 100%, pcie_share 0.
2. `compare/ab_bench.py` — шлёт одинаковые запросы и одновременно снимает per-thread CPU
   процесса движка: prefill/decode tok/s (engine's own timings), accept-rate драфта, и
   **самый загруженный поток + ядро, на котором он крутится** (host thread = tid == pid):

   ```sh
   .venv/bin/python compare/ab_bench.py --base http://127.0.0.1:8080            # DACAN
   .venv/bin/python compare/ab_bench.py --base http://127.0.0.1:8081 --base-proc "build-sm75/strata --serve"
   .venv/bin/python compare/ab_bench.py --runs 5 --max-tokens 512 --prompt-file my_prompt.txt
   ```
3. `compare/thread_cpu.py` — быстрый снимок «кто ест CPU» в работающем движке (оба сразу,
   `--seconds 20`), с ядром и affinity-маской каждого потока.
4. `nvidia-smi dmon -s um` — утилиты карт/памяти параллельно: узкое место в хосте видно как
   «карты простаивают, один поток ~100%».

Диагноз «упор в хост-поток» = host thread (tid == pid) стабильно 90-100% при загрузке карт
ниже ~70% и hit rate 100% / pcie_share 0 (кэш и PCIe уже не виноваты).

## 6. A/B переключатели (гипотеза → что менять → что смотреть)

Порядок: от дешёвых к дорогим. Меняем по одному флагу, замер `ab_bench.py --runs 5`.

| # | Гипотеза | Strata | DACAN | Смотрим |
| --- | --- | --- | --- | --- |
| 1 | Хост на «нулевом» ядре дерёт прерывания/пул-дрен | `--host-core last` | то же | CPU% host-потока, tok/s |
| 2 | Host-поток ещё и дренирует пул | `--no-host-worker` | то же | доля хоста, tok/s |
| 3 | Воркеры сидят на SMT-сibling ядра 0 (CPU 28) и душат хост | `--pool-cores 1-13,15-27` (без 0/28) | `--pool-workers 26`, `--threads`, `--numa` | хост CPU%, хвост фазы пула |
| 4 | PLE-таблица читается с диска в пути токена | `--ple-io ram` (RAM 500 GB позволяет), `--ple-inflight` | то же | prefill tok/s, host CPU% |
| 5 | Раздача окон: hand-off между стадиями | `--pipeline-windows 2`, `--prefill-pipe`, `--pcie-frac` | `--pipeline-windows` | decode tok/s, pcie_share |
| 6 | NVFP4 в prefill на Turing медленный | `STRATA_PREFILL_NVFP4=w4a8` / `fp16` | `DACAN_PREFILL_NVFP4` | prefill tok/s |
| 7 | Слишком большой resident-KV съедает слоты | `--kv-resident 20480` | то же | slots, hit rate |
| 8 | Слишком мало слотов / eviction | `--expert-cache N` | то же | hit rate, pcie_share |
| 9 | Драфт: много/offered мало accepted | `--spec 6`, `--spec-min-p 0.4`, `--mtp-q4 all`, `--mtp-hnorm stream` | то же | `drafts_accepted/drafts_offered` |
| 10 | Адаптивный тир дёргается на каждом окне | `--adapt-every 0` (off) против `1` | то же | хост CPU%, стабильность tok/s |
| 11 | Много мелких graph launch на окне | `--no-token-graph` (A/B), `--sync-every-layer` (диагностика) | то же | хост CPU% |
| 12 | Две сокеты: арена на 63 GB через одно кольцо | `STRATA_NUMA_ARENA=1` | `--numa` (14+14, host 0) | prefill/decode, memory bandwidth |

## 7. Статус запуска (сделано 2026-12-02)

DACAN остановлен (по явному разрешению), 4 карты отданы Strata. Прогнан весь сценарий:

1. ✅ репак `experts.bin` → `STRATA-data/packs/strata-nvfp4` (§1), `compare/convert_experts.py --verify` = OK.
2. ✅ `./run-swift-nvfp4.sh` → `experts loaded: 63.28 GiB at 3.41 GiB/s`, `session is up`,
   раскладка/слоты/pcie — см. §4 (отличаются от DACAN по §4-таблице, флаги одинаковые).
3. ✅ `curl :8081/health` = `{"status":"ok","loaded":true}`; `/metrics` — §4-таблица.
4. ✅ greedy-запрос: ответ осмысленный (объяснение MoE + «The capital of France…»),
   `drafts 134/191` — репак численно корректен, dense+эксперты работают вместе.
5. ✅ `compare/ab_bench.py` на Strata (8081) и на DACAN (8080) — результаты в §8,
   JSON в `compare/results/`.

## 8. A/B результат (замер 2026-12-02, `ab_bench.py --runs 3 --max-tokens 256`, greedy)

Один и тот же промпт (~939 токенов), температура 0, per-thread CPU процесса движка
снимался во время decode. JSON: `compare/results/ab-20261202-084607.json` (Strata),
`ab-20261202-084854.json` (DACAN).

| Метрика | Strata 0.1.70 | DACAN 0.1.42 | Δ |
| --- | --- | --- | --- |
| **decode tok/s** | **67.5** | **58.7** | +8.8 (+15%) |
| prefill tok/s | 91.7 | 83.2 | +8.5 (+10%) |
| draft accept % | 69.9 (134/191) | 67.0 (132/198) | +2.9 |
| **host-поток (main) CPU%** | **89.1** на core 0 | **94.4** на core 0 | −5.3 |
| pool-воркеры (топ) | ~9.4% каждый | ~19.4% каждый | −10 |
| потоков ≥50% CPU | 1 | 1 | — |

**Вывод.** Узкое место у обоих движков — **один хост-поток** (главный поток движка, tid == pid),
запinned на CPU 0, крутится 89–94% во время decode. Это **не** GPU-compute и **не** память:
карты в это время ~25–50% util, RAM свободна, expert-KV hit ~99.9%. Т.е. исходная гипотеза
про DACAN («одно ядро 100%») подтверждается — и то же самое видно у Strata.

При этом **Strata 0.1.70 быстрее на ~15% в decode (67.5 против 58.7 tok/s)** и ~10% в prefill
при *том же* хост-узком месте: его хост-поток нагружен даже *меньше* (89% против 94%), а
pool-воркеры — в 2 раза легче (9.4% против 19.4%). Иными словами, main-цикл декодирования в
0.1.70 эффективнее: меньше хост-работы на токен, больше токов при том же одном ядре.

Разница в `expert_slots_primary` (4608 против 5898, §4) — это отдельный фактор: DACAN держит
больше экспертов резидентными на VRAM. Чтобы чисто отделить эффект версии движка от эффекта
кэша, следующим шагом стоит выровнять `--expert-cache` вручную (например, Strata `--expert-cache 5898`
или DACAN `--expert-cache 4608`) и прогнать §8 заново.

Дальше — по одному флагу из §6 (дешёвые сначала): `--host-core last`, `--no-host-worker`,
`--pool-cores 1-13,15-27`, `--ple-io ram`, `STRATA_NUMA_ARENA=1`.

## 9. Почему горит одно ядро и что дало ускорение (диагностика 2026-12-02)

### 9.1 Причина горячего ядра

- Горит **главный host-поток** (tid == pid, `strata-host`), `%usr ≈ 99`, `%sys ≈ 0.4` —
  это не syscall/IO. В prefill он в среднем 0–16%, «одно ядро» в `top` там — сумма по
  потокам процесса (prefill GPU-bound).
- Стеки (gdb-сэмплинг, 10 сэмплов в decode): 8/10 — `Verifier::run` → `cudaStreamSynchronize()`
  → libcuda (spin-цикл); 2/10 — ручной spin `while (*seq < want) strata_cpu_pause()`
  (`engine/src/core/verify.cpp:4014`). Ни одного сэмпла в полезном CPU-коде.
- Почему sync крутит, а не спит: primary-контекст создаётся с дефолтным `cudaDeviceScheduleAuto`;
  при `C=4` контекстах ≤ `P=56` логических CPU CUDA выбирает **busy-spin**. Helper-контексты
  явно ставятся в `cudaDeviceScheduleSpin` (`remote_experts.cpp:88`, `STRATA_REMOTE_SPIN`).
  `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` в коде нет.
- Встроенный профайлер (`STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1`): окно 33.66 ms,
  verify 31.05 ms = сумма 4 последовательных GPU-стадий 5.67+7.65+7.68+10.15 = 31.15 ms;
  draft 1.98, commit/emit 0.62, adapt ~0.01. GPU util 11–37%.

**Вывод:** горячее ядро — симптом, а не узкое место. Узкое место — последовательные 4 GPU-стадии
verify (31 ms/окно); хост всё это время спин-ждёт. Освобождение ядра само по себе tok/s не поднимет.

### 9.2 A/B (greedy, 256 токенов, 3 прогона, тот же промпт ~939)

| Вариант | decode tok/s | accept % | host CPU% | cold-prefill 20k tok/s | текст |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline (serial stages) | 67.7 | 70.2 | 89.4 | 1666.7 | — |
| **`--pipeline-windows 2` (auto split)** | **90.9** | 66.0 | 86.8 | 1659.4 | идентичен |
| `STRATA_SPLIT_OVERLAP=1` | 78.1 | 70.0 | 87.1 | 1662.5 | идентичен |
| `--pipeline-windows 2` + split `12,24,36` | 80.3 | 63.9 | 89.1 | 1689.8 | идентичен |

JSON: `compare/results/ab-20261202-093703.json` (baseline), `-093941.json` (pw2),
`-094157.json` (overlap), `-094515.json` (pw2b).

- **`--pipeline-windows 2` — лучший: +34% decode**, prefill без изменений, текст идентичен.
  Лог: `two verifiers per stage, 4 stages overlap across windows (decode too)`;
  цена — 203 MiB кэша CUDA0, 99% экспертов остаются резидентными.
- `STRATA_SPLIT_OVERLAP=1`: +15%, но с pipeline несовместим; как замена хуже.
- Ровный сплит `12/12/12/12` **хуже auto** (80.3): кэш даже лучше (100% resident), но изменился
  численный путь и accept упал (63.9% против 66.0%) → меньше токенов на окно. Auto split
  (9/13/13/13) оставлен.

### 9.3 Что включено сейчас

`terminal/strata-swift-nvfp4.json` содержит `--pipeline-windows 2` (бэкап без него:
`terminal/strata-swift-nvfp4.json.bak-pre-pipeline`). Проверка после `./start.sh`:
decode 92–94 tok/s, pipeline в логе, текст идентичен бенчмарку baseline.
Дальнейшие кандидаты (не включены): `STRATA_SPLIT_OVERLAP=1` несовместим с pipeline;
`--spec 6`, `--adapt-async 1` (тоже выключает pipeline), патч `cudaDeviceScheduleBlockingSync`
для освобождения ядра (tok/s не меняет).

## 10. P2P hand-off и порядок карт (ветка `feature/split-p2p`, 2026-12-02)

Ветка от `main` (8db8753), коммит `0feaef3`. Изменения:

- **prefill**: P2P-маршрут chunk hand-off существовал в коде, но был завязан на чужой флаг
  `STRATA_MMQ_TIER_SORT`. Отвязан: теперь `STRATA_SPLIT_P2P` (default on, fallback на host-маршрут).
- **decode**: выделение hand-off буфера вынесено в `split_handoff_buffer(bytes, dev_from, dev_to)`
  и подключено к **обоим** верификаторным наборам — serial split (раньше P2P был только здесь,
  `STRATA_P2P_HANDOFF=1`) и `--pipeline-windows` (буферы `hand_b` раньше умели только pinned host).
  P2P-буфер живёт в VRAM **принимающей** стадии; продюсер пишет по ссылке.

Зонд (реальные пары карт, `~/tmp/strata/p2p_probe`):

| payload | P2P (NVLink 0↔3) | host route |
| --- | ---: | ---: |
| 128 KiB | 7.7 µs | 41.9 µs |
| 1 MiB | 27.7 µs | 259.3 µs |
| 32 MiB | 718 µs (46.7 GB/s) | 7958 µs (4.2 GB/s) |

Вывод зонда (частично неверный, см. 10.1): выигрыш латентностный, на малых payload'ах.

### 10.1 Матрица {pipeline, serial} × {P2P, host}, порядок 0321

`ab_bench --runs 5 --warmup 3 --max-tokens 256`, greedy; `~/tmp/strata/p2p-matrix2.txt`.

| Вариант | decode tok/s | accept % | cold-prefill 20k tok/s |
| --- | ---: | ---: | ---: |
| pipeline + host | **90.3** | 65.6 | 1670.5 |
| pipeline + **P2P** (3/3 границы) | **90.0** | 65.6 | 1663.3 |
| serial + host | **67.5** | 70.5 | 1665.7 |
| serial + **P2P** | **67.8** | 70.6 | 1666.9 |

**P2P-маршрут в decode — нейтрален** (±0.3 tok/s, шум в обе стороны). Причина: реальная
decode-рука — **zero-copy mapped-память** (`cudaHostAllocMapped`, GPU пишет/читает окно
PCIe напрямую), на критическом пути нет ни D2H, ни host sync, ни H2D. Зонд мерил bulk-копии
(оптимистичный прокси), а не mapped-чтение; mapped-рука и так близка к P2P по задержке.
P2P-маршрут остаётся в ветке как фича совместимости/корректности (фолбэк: `STRATA_P2P_HANDOFF`
не задан; prefill: `STRATA_SPLIT_P2P=0`), на наших картах прироста не даёт.

### 10.2 Матрица порядка карт × {P2P, master-поведение}

Топология (проверено: `nvidia-smi --query-gpu=pcie.link.width.current`, `nvidia-smi topo -m`):

- NVLink-пары (NV2): **0↔3**, **1↔2**; PHB-пары: **0↔1**, **2↔3**; SYS (P2P нет): 0↔2, 1↔3.
- PCIe: GPU0/1 — **x16**, GPU2/3 — **x8** (gen1).
- Любая цепочка из 4 стадий = 2 NVLink-hop + 1 PHB-hop (NVLink-рёбра — matching, чисто
  NVLink-цепочки топологически не существует). Выбор — **какая пара несёт PHB-hop**.
- `--gpu A,B,C,D` задаёт `CUDA_VISIBLE_DEVICES`: стадия i → i-я карта списка; master-стадия
  (primary, 9 слоёв + MTP-драфтер + 203 МБ второго верификатора) — на первой карте.

| Вариант | цепочка | PHB-hop | decode | accept | prefill 20k |
| --- | --- | --- | ---: | ---: | ---: |
| f_0321 (P2P) | 0→3→2→1 | 3→2, **x8↔x8** | 90.4 | 65.6 | 1666.6 |
| f_2103 (P2P) | 2→1→0→3 | 1→0, x16↔x16 | 90.3 | 65.6 | 1677.3 |
| f_3012 (P2P) | 3→0→1→2 | 0→1, x16↔x16 | 90.5 | 65.8 | 1674.9 |
| m_0321 (master) | 0→3→2→1 | 3→2, x8↔x8 | 90.3 | 65.6 | 1647.8 |
| m_2103 (master) | 2→1→0→3 | 1→0, x16↔x16 | 90.1 | 65.6 | 1652.1 |
| m_3012 (master) | 3→0→1→2 | 0→1, x16↔x16 | 90.0 | 65.6 | 1648.7 |

`m_*` — тот же бинарь с `STRATA_SPLIT_P2P=0` и без `STRATA_P2P_HANDOFF`: на host-маршруте
код идентичен master'у (P2P-ветки не срабатывают), отдельная сборка `main` не нужна.

**Все порядки идентичны (90.0–90.5 tok/s)**:

- вариант «вместо x8-hop'а — nvlink–x16–nvlink» (PHB-hop между x16-картами) — это порядки
  **2103/3012**, он в таблице: разницы нет;
- master-стадия на x8-карте (2103: карта 2, 3012: карта 3) — тоже не меняет decode:
  x8/x16 важны для загрузки весов и PCIe-трафика, а в steady-state всё резидентно в VRAM
  (`--kv-resident 32768`, expert cache, conversation cache выключен) и hand-off'ы
  перекрываются вычислением соседнего окна (pipeline).

Когда порядок реально важен: гетерогенный парк (медленной карте — меньший чанк; auto split
сам так и размещает). Для 4 идентичных 2080 Ti — wash.

Скрипт и сырые логи: `~/tmp/strata/p2p_order_matrix.sh`, `~/tmp/strata/p2p-order-matrix.txt`,
`~/tmp/strata/p2p-matrix2.txt`; конфиги `o_*.json` / `n_*.json` в `~/tmp/strata/`.
