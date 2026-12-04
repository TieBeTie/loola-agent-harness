# Loola agent harness: динамические тулы и сжатие контекста без поломки префиксного кэша

Может ли минимальный кодинг-агент подгружать тулы по требованию и сжимать историю при переполнении окна и при этом брать почти весь промпт из префиксного кэша сервера?

**Да, цель достигнута.** Длинная задача решена обеими версиями (тесты 8/8, метки 8/8), а новая версия читает вдвое меньше токенов и остаётся внутри окна:

```math
\underbrace{\mathrm{success}:1\to1,\quad\mathrm{recall}:1\to1}_{\text{качество сохранено}},\qquad
\underbrace{\mathrm{promptTok}:105\,282\to49\,968}_{-53\%},\qquad
\underbrace{\mathrm{newTok}:44\,578\to32\,624}_{-27\%},\qquad
\underbrace{\mathrm{peakCtx}:18\,579\to8\,769}_{\text{окно }16\,000},\qquad
\underbrace{\mathrm{toolsTok}:816\to271}_{\text{в каждом запросе}}
```

При окне 8 000 токенов старая версия упирается в окно и не решает задачу, а новая один раз сжимает историю и решает её полностью, сохранив все метки через сжатие:

```math
\underbrace{\mathrm{success}:0\to1}_{\text{окно }8\,000},\qquad
\underbrace{\mathrm{compactions}=1,\quad\mathrm{recompute}=2\,655\ \text{токенов}}_{\text{цена одного сжатия}},\qquad
\underbrace{\mathrm{recall}:0\to1}_{\text{8 из 8 меток}},\qquad
\underbrace{\mathrm{peakCtx}=6\,005\le8\,000}_{\text{в окне}}
```

<sub>`nvidia/nemotron-3.5-super-vl:free`, один запуск на версию; подробности и оговорки в [Результатах](#результаты).</sub>

## Критерии

Задание выполнено, если улучшенный харнесс на той же длинной задаче и той же модели сохраняет или повышает успешность и снижает расход, а каждая метрика ниже измерена как `baseline → improved`. Каждая группа проверяет свою часть цели; все метрики пишутся в `logs/run-*.json` ([metrics.py](metrics.py), тесты в [tests/test_metric_units.py](tests/test_metric_units.py)).

| Цель | Метрика | Лучше |
| :--- | :--- | :--- |
| Успешность | `success` (внешний скрипт проверки), `pass^k` (решено во всех k запусках) | ↑ |
| | `turns`, `tool_errors`, `wasted_turns` (повторённые вызовы) | ↓ |
| | `self_fixed` (ошибки, исправленные самой моделью), `harness_caught` (ошибки, перехваченные харнессом) | ↑ / отчёт |
| Расход токенов | `prompt_tok`, `new_tok = prompt_tok − cached_tok`, `out_tok`, `cost_per_success` | ↓ |
| Префиксный кэш | `hit_rate = cached_tok / prompt_tok` | ↑ |
| | `ttft_mean_s` (время до первого токена) | ↓ |
| Подгрузка тулов | `tools_tok_est` (схемы тулов в каждом запросе), `missed_loads`, `unused_loads` | ↓ |
| | `loads` | отчёт |
| Сжатие истории | `peak_ctx` | ≤ окно |
| | `recompute_tok` (пересчитано после сжатия) | ↓ |
| | `recall` (факты, пережившие сжатие) | ↑ |
| | `compactions` | отчёт |
| Задержка | `wall_time_s` | ↓ |

## Контекст

```math
\begin{aligned}
&\mathrm{hist}_0=(\mathrm{sysPrompt},\ \mathrm{task}),&&\text{Рассмотрим агента, история которого начинается с системного промпта и задачи;}\\
&(\mathrm{text}_t,\ \mathrm{calls}_t)=\mathrm{LLM}(\mathrm{hist}_{t-1};\ \mathrm{tools}),&&\text{на шаге } t \text{ модель отвечает текстом или вызовами тулов,}\\
&\mathrm{hist}_t=\mathrm{hist}_{t-1}\,\|\,(\mathrm{callMsg}_t,\ \mathrm{result}_k)_{k\in\mathrm{calls}_t},&&\text{и вызовы с результатами дописываются в конец.}\\
&|\mathrm{sysPrompt}|+|\mathrm{tools}|+|\mathrm{hist}_t|\le\mathrm{window},&&\text{Трудность: история растёт без границы,}\\
&|\mathrm{tools}|\ \text{растёт с числом тулов},&&\text{описание каждого тула оплачивается на каждом шаге,}\\
&\mathrm{hitRate}=\mathrm{cachedTok}/\mathrm{promptTok},&&\text{а любая правка префикса заставляет сервер пересчитать всё после неё.}
\end{aligned}
```

## Цель

Удержать запуск в окне и описания тулов вне промпта<br>при наибольшей успешности и наименьшем числе пересчитанных токенов.

```math
\begin{aligned}
\max_{\mathrm{cfg}}\quad&\mathrm{success}(\mathrm{cfg})\\
\text{затем}\ \min_{\mathrm{cfg}}\quad&\mathrm{newTok}(\mathrm{cfg})=\mathrm{promptTok}-\mathrm{cachedTok}\\
\text{при}\quad&\mathrm{peakCtx}(\mathrm{cfg})\le\mathrm{window}.
\end{aligned}
```

# Задача 1

Описать харнесс так, чтобы каждый механизм был одним отображением с фиксированным контрактом, и измерить каждую цель своей метрикой.

| Версия | Тулы в запросе | Сжатие | Ошибки | Запуск |
| :--- | :--- | :--- | :--- | :--- |
| Общая модель | $`\displaystyle \mathrm{tools}:\ \text{неизменны за запуск}`$ | $`\displaystyle \Phi_{\rm compact}:\ \mathrm{hist}\mapsto(\mathrm{sysPrompt},\mathrm{task},\mathrm{summary},\mathrm{tail})`$ | $`\displaystyle \mathrm{error}\mapsto\begin{cases}\text{модели},&\text{она может исправить}\\\text{харнессу},&\text{детерминированно}\end{cases}`$ | |
| [Baseline](agent.py)<br>[baseline-long.json](configs/baseline-long.json) | $`\displaystyle \mathrm{tools}^{(0)}=\{\text{все 12 схем}\}`$ | $`\displaystyle \text{нет: }\mathrm{hist}\ \text{растёт, пока сервер не откажет}`$ | $`\displaystyle \text{все ошибки уходят модели текстом;}\ \text{ошибка HTTP роняет запуск}`$ | `python harness.py --config configs/baseline-long.json` |
| [Improved](harness.py)<br>[improved-long.json](configs/improved-long.json) | $`\displaystyle \begin{aligned}&\mathrm{tools}^{(1)}=\{\mathrm{bash},\ \mathrm{tool\_search},\ \mathrm{use\_tool},\ \mathrm{load\_skill}\}\\&\text{каталог: строка на тул и скилл в }\mathrm{sysPrompt}\\&\text{схемы и скиллы приходят результатами тулов}\end{aligned}`$ | $`\displaystyle \begin{aligned}&\text{порог: }\widehat{\mathrm{prompt}}_t>0.75\cdot\mathrm{window}\\&\mathrm{summary}=\mathrm{LLM}(\mathrm{hist}\,\|\,\text{«сожми»})\ \ \text{(из кэша)}\\&\mathrm{tail}=\text{последние ходы}\le\mathrm{keepRecent},\ \text{разрез по ходу}\\&\text{загруженные схемы повторены в summary}\end{aligned}`$ | $`\displaystyle \begin{aligned}&\text{модели: битый JSON, неверные аргументы + схема,}\\&\quad\text{неизвестный тул + похожие имена, код}\ne0\\&\text{харнессу: повтор HTTP 429/5xx, обрезка вывода,}\\&\quad\text{переполнение окна}\to\Phi_{\rm compact}\end{aligned}`$ | `python harness.py --config configs/improved-long.json` |

Все константы лежат в [config.json](config.json); конфиг запуска в [configs/](configs/) называет его `base` и переопределяет только отличия, а также задачу `run.task`, подготовку `run.setup` и проверку `run.check`.

## Длинная задача

[bench/make_long_task.py](bench/make_long_task.py) создаёт пакет из 8 модулей с ошибками и тестами, всего около 43 тысяч символов кода, больше окна в 16 тысяч токенов. Агент сначала один раз запускает `start.py`, который печатает метку сборки каждого модуля и удаляет себя, затем чинит модули, пока тесты не пройдут, и в конце пишет `REPORT.md` с метками. Метки есть только в истории агента, поэтому их доля в отчёте и есть `recall` после сжатия. Проверка: [bench/check_long_task.py](bench/check_long_task.py) печатает `TESTS a/8` и `RECALL b/8`.

# Результаты

Длинная задача, `nvidia/nemotron-3.5-super-vl:free` через OpenRouter, окно харнесса 16 000 токенов, по **одному** запуску на версию, лимит 140 с на запуск ([logs/matrix-long-free.json](logs/matrix-long-free.json), логи `logs/*-long-0.out`).

| Метрика | baseline | improved |
| :--- | :--- | :--- |
| `success` (тесты 8/8 и метки 8/8) | 1 | 1 |
| `recall` | 1.0 | 1.0 |
| `turns` | 11 | 9 |
| `prompt_tok` | 105 282 | **49 968** |
| `new_tok` (пересчитано сервером) | 44 578 | **32 624** |
| `out_tok` | 3 851 | 3 882 |
| `tools_tok_est` (схемы в каждом запросе) | 816 | **271** |
| `peak_ctx` | 18 579 > окна | **8 769** |
| `hit_rate` | 0.58 | 0.35 |
| `tool_errors` | 0 | 8 |
| `missed_loads` | 0 | 17 |
| `compactions` | 0 | 0 |
| `wall_time_s` | 68 | 72 |

```math
\underbrace{\mathrm{promptTok}:105\,282\to49\,968}_{-53\%},\qquad
\underbrace{\mathrm{newTok}:44\,578\to32\,624}_{-27\%},\qquad
\underbrace{\mathrm{peakCtx}:18\,579\to8\,769}_{\text{baseline вышел за окно 16k}}
```

Сжатие: та же задача и модель, окно **8 000** токенов ([configs/baseline-long-8k.json](configs/baseline-long-8k.json), [configs/improved-long-8k.json](configs/improved-long-8k.json), [logs/matrix-long-8k.json](logs/matrix-long-8k.json)). Без сжатия харнесс останавливает запуск при переполнении окна, как сервер, который отказал бы в запросе.

| Метрика | baseline, 8k | improved, 8k |
| :--- | :--- | :--- |
| `success` | 0 (окно превышено на 6-м шаге) | **1** (тесты 8/8) |
| `recall` | 0/8 | **8/8** после сжатия |
| `compactions` | 0 | 1 |
| `recompute_tok` (пересчёт после сжатия) | — | 2 655 |
| `peak_ctx` | 7 861 → 8 214 > окна | 6 005 |
| `prompt_tok` | 27 258 | 47 438 |
| `new_tok` | 18 586 | 30 094 |
| `hit_rate` | 0.32 | 0.37 |
| `tool_errors` | 0 | 10 |
| `wall_time_s` | 32 | 90 |

Наблюдения:
- Обе версии решили задачу; новая прочитала вдвое меньше токенов и осталась внутри окна, старая вышла за него (модель реального окна 1M, поэтому не упала).
- Модель почти не вызывала `tool_search`, а звала тулы каталога напрямую по одной строке описания (`missed_loads` 17); харнесс их выполняет, отсюда 8 ошибок аргументов, каждая с возвратом схемы.
- `hit_rate` ниже у новой версии; причина не исследована (у бесплатного провайдера кэш не гарантирован, запусков по одному).
- При окне 16 000 сжатие не понадобилось (`peak_ctx` < порога 12 000); при окне 8 000 оно сработало один раз и стоило 2 655 пересчитанных токенов, а все 8 меток, напечатанных до сжатия, дошли до отчёта через сводку.

Не измерено: разброс (нужно ≥ 3 запусков на версию) и `pass^k` по нескольким запускам. Ранее: на `openai/gpt-4o-mini` одинаковый префикс отдал из кэша 1920 из 2039 токенов (`python check_cache.py`); демо-задача на `gpt-4.1-mini` решена обеими версиями.

# Вопросы задания

**1. Как сделать compaction и подгрузку скиллов так, чтобы не инвалидировать Prompt Cache (KV-cache префикса) на каждом шаге?**

Корректнее поставить вопрос так: как максимизировать общий префикс KV-cache до и после compaction.

```math
\begin{aligned}
&\mathrm{hist}=(\underbrace{\mathrm{sysPrompt},\ \mathrm{task}}_{\text{не меняются}},\ \underbrace{\mathrm{summary},\ \mathrm{tail}}_{\text{после сжатия}}),&&\text{Системный промпт и задача стоят в начале, так как они не меняются;}\\
&\mathrm{hist}_t=\mathrm{hist}_{t-1}\,\|\,\mathrm{result}_k,&&\text{схемы тулов и тексты скиллов приходят результатом тула в конец истории,}\\
&\mathrm{summary}=\mathrm{LLM}(\mathrm{hist}\,\|\,\text{«сожми»}),&&\text{а запрос на сводку продолжает старую историю и тоже читается из кэша.}
\end{aligned}
```

Есть разные стратегии, какие скиллы и тулы оставлять после сжатия: можно посчитать статистику вызовов (`loads`, `missed_loads`) и взять top-k самых частых, можно оставить решение за моделью. Сейчас харнесс повторяет в сводке все загруженные схемы и скиллы.

**2. Какие ошибки тулов нужно отдавать обратно модели для самоисправления, а какие перехватывать детерминированно на уровне харнесса?**

При вызове моделью тула ошибка может быть как в сигнатуре вызова, так и в самом инструменте.

```math
\mathrm{error}\mapsto\begin{cases}
\text{модели: подсказка со схемой и просьба вызвать снова},&\text{ошибка в сигнатуре: битый JSON, неверные аргументы, неизвестное имя},\\
\text{модели: результат целиком},&\text{команда честно упала: код}\ne0,\ \text{тесты не прошли},\\
\text{харнессу: повтор},&\text{временная ошибка среды: сеть, 429, 5xx},\\
\text{харнессу: лог для исправления},&\text{ошибка внутри инструмента: модели короткое сообщение.}
\end{cases}
```

Ошибки внутри инструмента нужно перехватывать, чтобы исправлять сам харнесс. Пример из прогонов: `grep` по одному файлу всегда отвечал «нет совпадений», модель не могла это исправить; ошибку нашли по логу и исправили тестом [tests/test_tools.py](tests/test_tools.py).

# Запуск

```
pip install -r requirements.txt
echo LLM_API_KEY=... > .env
python -m pytest -q tests                            # 26 тестов, поддельный сервер, ключ не нужен
python harness.py --config configs/improved-long.json
```

| Файл | Роль |
| :--- | :--- |
| [agent.py](agent.py) | исходный цикл из задания и метрики |
| [harness.py](harness.py) | улучшенный цикл: динамические тулы и скиллы, сжатие, политика ошибок |
| [tools.py](tools.py) | реестр тулов, проверка аргументов, обрезка вывода |
| [llm.py](llm.py) | клиент `/chat/completions`: потоковый ответ (TTFT), повторы |
| [metrics.py](metrics.py) | метрики запуска и сводка по запускам |
| [skills/](skills/) | примеры скиллов, подгружаются по требованию |
| [bench/](bench/) | длинная задача и её проверка |
| [AGENTS.md](AGENTS.md) | заметки для кодинг-агентов; лог сессии в [logs/](logs/) |
