
## Второе переключение той же линии — 2026-12-15 22:40-23:00 (`FNX_LOAD_PIPE`)

Мерка, а не догадка: окно `20261215_220246` (три плеча, живой трафик) дало `placed 20.7 -> 10.1 s`,
`loaded 42.3 -> 31.5 s` при `fnx: FNX_LOAD_PIPE on: 156 of 192 card-layers`, `gpu_used=14.46 GiB`,
`host_pinned=0.14 GiB`, `free_vram` 6.55/6.54/6.55 GiB. Пины вывода не сдвинулись: текст
`008c0210046d79855850f77bdd639a30` (395 знаков) во всех трёх плечах, 19 строк first-token float32
логитов -> `4e046432d4afa92aca513ad26b610f4c` (живой прод-эталон); единственная отличающаяся строка
в плече `pipe` - посторонний запрос в его окне. Подробные числа и разбор: `docs/exp/load_pipe_2026-12-15.md`.

| | было | стало |
|---|---|---|
| образ | `SHIP-ALL/arm-base/src/split/strata-split-4` | тот же путь, новое содержимое |
| md5 | `05531811fbf1e917cf8429353e838458` | `484eb87bdd40ba25bebe508863b97efb` |
| build-id | `a46cfcaf6a8193bdb6e636f52516636a08a3ae52` | `394a46776cff34b5003235730b99e0b77be062bf` |
| mtime | 2026-12-15 14:03:07 | 2026-12-15 22:40 |
| коммит | `c210434ec` (тег `prod-tp4-2026-12-15`) | `c54972c5b` (тег `prod-tp4-2026-12-15b`) |

Ключевое отличие в конфиге: `FNX_LOAD_PIPE` больше **не runtime-ключ**, он запиннен в `static_params.hpp`
как `1`. Проверено на месте: `arm_preflight.py --set FNX_LOAD_PIPE=0` на новом образе отвечает
`CONFIG DRIFT: FNX_LOAD_PIPE=0 was passed, but this build is compiled with FNX_LOAD_PIPE=1`, без ключа
гейт проходит. Прежнее окно меряло его как env-переключатель, теперь выключенная цепочка - это другой образ.

Оффлайн-гейты на этом же дереве: `q20c --mode q8` (303 тензора, gather/cols/split равны, digest
`781319a0bce37a77` с обеих сторон), `--mode plan` (72/72), `--mode experts` (72/72 byte-identical),
`split_q8split_parity` (три стороны, в т.ч. ядро карты) PASS.

Откат - один шаг: образ прежнего прода сохранён как `SHIP-ALL/arm-base-prev-05531811/src/split/strata-split-4`,
возврат = `~/start_prod stop`, вернуть `"exe"` на этот путь (или на `c210434ec` / тег `prod-tp4-2026-12-15`),
`~/start_prod start`. Новый образ не меняет ни квантизацию, ни набор экспертов, ни decode-ядра.
