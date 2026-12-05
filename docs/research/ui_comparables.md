# Как устроены интерфейсы похожих продуктов

Исследование 05.12.2026 (агент, веб-поиск). Пометки: **[ист.]** — подтверждено источником, **[догадка]** — вывод.

## Продукты

| Продукт | Экраны и разделы | Заметки |
|---|---|---|
| Vivacity (город) | Home — Network Overview (карта датчиков) — Analysis (один день / тренд / «до и после») — Download и API, Sensor management, Settings [ист., [PKB](https://vivacitylabs.atlassian.net/wiki/spaces/PKB/pages/2600697877)] | Home: итоги с % к прошлому периоду, «типичный день» будни/выходные, доли видов транспорта [ист., [Homepage](https://vivacitylabs.atlassian.net/wiki/spaces/PKB/pages/2586476560/Homepage)]. Видео нет — размытый снимок раз в 5 мин [ист., [Sensor image](https://vivacitylabs.atlassian.net/wiki/spaces/PKB/pages/2600960022/Sensor+image)]. Треки линиями поверх снимка [ист., [Tracks](https://vivacitylabs.atlassian.net/wiki/spaces/PKB/pages/2600140953/Tracks+View)]. «Откуда — куда» — таблица пар зон [ист., [Turning](https://vivacitylabs.atlassian.net/wiki/spaces/PKB/pages/2600370212/Turning+Counts)]. |
| Numina (пешеходы) | Дашборд, API, отчёты | Тепловая карта, линии желаемого движения, тренды [ист., [Boston](https://www.boston.gov/departments/new-urban-mechanics/numina-street-sensors)]. Кадры обрабатываются и удаляются на датчике; раз в час один кадр уходит для контроля качества [ист., [Portland TPA](https://efiles.portlandoregon.gov/Record/16482884/file/document)]. |
| Xovis | Веб-интерфейс датчика (мастер настройки, зоны, живой кадр) + облако HUB/FLOW (аналитика, отчёты, выгрузка) [ист., [PR](https://prnewswire.com/news-releases/xovis-launches-cloud-based-offers-to-rethink-people-flow-more-than-simply-counting-people-301273856.html)] | 4 уровня приватности, от видео (только на монтаже) до серого фона с треками [ист., [Vemco](https://intercom.help/vemco/en/articles/15445399-xovis-sensor-security-privacy-guide)]. |
| HikCentral | Web Client (настройка, отчёты) + Control Client (видео) | Heat Analysis: по числу людей или времени задержки, день/неделя/месяц, рейтинг зон, Excel/CSV/PDF, рассылка [ист., [doc](https://enpinfo.hikvision.com/hkwsen/unzip/20230830144955_12918_doc/GUID-8F77C9B6-1837-412C-9C78-5C66659103B2.html)]. |
| Trassir | Оператор и администратор раздельно | Три тепловые карты: где стояли, где двигались, треки с направлением; фильтры класс, время, скорость [ист., [manual](https://storage.trassir.com/manual/en/operator-heatmap-on-map.html)]. |
| Macroscop | «Конфигуратор» (админ) и «Клиент» (оператор) | [ист., [docs](https://macroscop.com/wp-content/uploads/2025/03/admin-guide-part2-4.3.pdf)] |
| Ivideon | Облачный кабинет | Тепловая карта в общем интерфейсе [ист., [retail.ru](https://www.retail.ru/rbc/pressreleases/ivideon-zapustil-teplovye-karty-dlya-analiza-poseshchaemosti-v-offlayne/)]. |
| Frigate | Live, Review, Explore, Exports, Settings (зоны на кадре) [ист., [docs](https://docs.frigate.video/usage/review)] | Архив событий, статистики нет [догадка]. |
| Miovision | Исследования и постоянный счёт | Сравнение неделя/месяц/сезон; фильтры вид транспорта, место, даты, дни недели [ист., [Cambridge](https://www.cambridgema.gov/departments/opendata/news/2024/02/dataspotlightexploretrafficpatternsonmiovisiondashboard)]. |
| Placer.ai | Overview места: визиты по часам и дням, время пребывания, сравнение мест [ист., [help](https://connect.placer.ai/use-cases/overview-of-the-properties-section)] | «На одном экране главное о месте». |

## Общий паттерн

- Настройка и аналитика разведены, часто в разные приложения [ист.].
- Городские продукты аналитику видео не показывают: снимок без людей или серый фон, поверх — треки и зоны [ист.].
- Повторяющийся набор: главная с итогами — разбор метрики с фильтрами место/период/класс — пространство (тепловая карта, треки, зоны на кадре) — выгрузка — источники и редактор зон.

## Приёмы для понятности

1. Число рядом с нормой: «+12% к среднему» (Vivacity Typical Totals) [ист.].
2. Всё про пространство — на фото места, у зон человеческие имена, без координат и номеров треков [догадка].
3. Над графиком — вывод одной фразой [догадка].
4. «Типичный день» вместо сырой ленты; один цвет на класс на всех графиках [ист. + догадка].
5. «Как посчитано»: точность из экспериментов и сколько часов записи в цифрах [догадка].

## Не делать на хакатоне

Логины и роли, тревоги, конструктор дашбордов, карту города, видео для аналитика, отчёты по расписанию, мобильную версию.
