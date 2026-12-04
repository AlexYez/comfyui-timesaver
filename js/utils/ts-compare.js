// TS Compare — шторка «до и после» прямо в ноде.
//
// Две ветки, потому что материал разный: пара одиночных кадров приходит двумя
// PNG (сравнивают детали, и сжатие уничтожило бы ровно их), а пачка — одним
// файлом, где A лежит над B. Почему именно так, а не два плеера, — в шапке
// `_compare_video.js` и в самой ноде.

import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

import { TS_UI_CLASS, ensureThemeStyles, pickLocaleStrings } from "../_theme.js";
import { addResizableDomWidget } from "../_dom_widget.js";
import { openFullscreenOverlay } from "../_fullscreen.js";
import { createCompare } from "../_studio/_compare.js";
import { createVideoCompare } from "./_compare_video.js";

const EXTENSION_ID = "ts.compare";
const NODE_TYPE = "TS_Compare";
const UI_KEY = "ts_compare";
const DOM_WIDGET = "ts_compare_view";
const PROP_PAYLOAD = "ts_compare_payload";
const STYLE_ID = "ts-compare-styles";

const STRINGS = {
    en: {
        idle: "Run the graph to compare",
        play: "Play",
        pause: "Pause",
        playHint: "Play the assembled clip — it never starts on its own",
        seekHint: "Position in the clip",
        before: "A",
        after: "B",
        fullscreen: "Fullscreen (Esc to leave)",
        working: "Assembling the comparison…",
    },
    ru: {
        idle: "Запустите граф, чтобы сравнить",
        play: "Играть",
        pause: "Пауза",
        playHint: "Проиграть собранный ролик — сам он не запускается",
        seekHint: "Место в ролике",
        before: "A",
        after: "B",
        fullscreen: "Во весь экран (выход — Esc)",
        working: "Собираю сравнение…",
    },
};

function ensureStyles() {
    ensureThemeStyles();
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
.ts-compare{display:flex;flex-direction:column;height:100%;min-height:0}
/* ⚠️ position:relative ОБЯЗАТЕЛЕН: шторка пары кадров (.ts-cmp в
   js/_studio/_compare.js) лежит вне потока — position:absolute;inset:0, — и без
   позиционированного хозяина ищет containing block выше по дереву. В Nodes 1.0
   это сходило с рук: корень DOM-виджета там position:fixed и случайно совпадал
   с панелью. В Nodes 2.0 все предки виджета static, и шторка уезжала вверх,
   накрывая ряды fps / label_a / label_b (замерено: ручка вставала на y=87
   высотой 256 при панели 206…364; после правки — ровно по панели).
   Видео-шторку это не задевает: её корень лежит в потоке. */
.ts-compare__slot{flex:1 1 auto;min-height:0;display:flex;position:relative}
.ts-compare__slot > *{flex:1 1 auto;min-width:0;min-height:0}
.ts-compare__idle{
  flex:1 1 auto;display:flex;align-items:center;justify-content:center;
  text-align:center;padding:16px;font-size:var(--ts-fs-sm);color:var(--ts-muted);
  border:1px dashed var(--ts-border);border-radius:var(--ts-radius)}

/* Полоса сборки. Живёт на уровне НОДЫ, а не внутри плеера: на первом прогоне
   плеера ещё нет, а знать, что работа идёт, надо именно тогда. */
.ts-compare__progress{
  flex:0 0 auto;height:3px;margin-top:6px;border-radius:2px;
  background:var(--ts-border-soft);overflow:hidden;
  opacity:0;transition:opacity .15s ease}
.ts-compare__progress.is-busy{opacity:1}
.ts-compare__fill{
  height:100%;width:0%;border-radius:2px;background:var(--ts-accent);
  transition:width .2s linear}

/* ⚠️ Неопределённый режим. ComfyUI сообщает про эту ноду только «работает» и
   «готово» (value 0 / max 1), без долей — замерено на сокете. Показывать в
   таком случае ноль процентов честнее всего движением: человеку нужно знать,
   что работа идёт, а не сколько именно осталось. */
.ts-compare__progress.is-endless .ts-compare__fill{
  width:35%;transition:none;animation:ts-compare-sweep 1.1s ease-in-out infinite}
@keyframes ts-compare-sweep{
  0%{margin-left:-35%}
  100%{margin-left:100%}
}
@media (prefers-reduced-motion:reduce){
  .ts-compare__progress.is-endless .ts-compare__fill{animation:none;width:100%;opacity:.5}
}

/* Кнопка полного экрана у пары кадров. Лежит ПОВЕРХ картинки в углу, поэтому
   полупрозрачная тёмная подложка и светлый значок, а не токены темы: обязана
   читаться и на белом небе, и на чёрной тени. До наведения почти прозрачна —
   не мешает смотреть сам кадр. */
/* Внизу справа: верхние углы заняты подписями сторон (label_a / label_b). */
.ts-cmp__expand.ts-ui-btn{position:absolute;bottom:8px;right:8px;z-index:3;
  background:rgba(0,0,0,.42);border-color:rgba(255,255,255,.25);color:rgba(255,255,255,.95);
  opacity:.55;transition:opacity .12s ease,background .12s ease}
.ts-cmp:hover .ts-cmp__expand.ts-ui-btn{opacity:1}
.ts-cmp__expand.ts-ui-btn:hover:not([disabled]){background:rgba(0,0,0,.62);border-color:rgba(255,255,255,.45)}
`;
    document.head.appendChild(style);
}

function viewUrl(payload, filename) {
    const params = new URLSearchParams({
        filename: String(filename || ""),
        subfolder: String(payload.subfolder || ""),
        type: String(payload.type || "temp"),
        // ⚠️ Кэш браузера иначе показывает прошлый прогон: имя временного файла
        // новое, но при повторе с тем же именем сравнение бы «не обновилось».
        rand: String(Math.random()),
    });
    return api.apiURL(`/view?${params}`);
}

function setupCompare(node) {
    if (node.__tsCompare) return;
    ensureStyles();
    const t = pickLocaleStrings(STRINGS);

    const root = document.createElement("div");
    root.className = `${TS_UI_CLASS} ts-compare`;

    const slot = document.createElement("div");
    slot.className = "ts-compare__slot";

    const idle = document.createElement("div");
    idle.className = "ts-compare__idle";
    idle.textContent = t.idle;
    slot.appendChild(idle);

    const progress = document.createElement("div");
    progress.className = "ts-compare__progress";
    const fill = document.createElement("div");
    fill.className = "ts-compare__fill";
    progress.appendChild(fill);

    root.append(slot, progress);

    /**
     * Ход сборки. `null` — убрать полосу, число 0..1 — доля, `true` — работа
     * идёт, но долей нам не сообщили.
     */
    const setProgress = (value) => {
        if (value === null) {
            progress.classList.remove("is-busy", "is-endless");
            return;
        }
        progress.classList.add("is-busy");
        if (value === true) {
            progress.classList.add("is-endless");
            fill.style.width = "";
            return;
        }
        progress.classList.remove("is-endless");
        fill.style.width = `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
    };

    // Обе шторки создаются лениво: за прогон нужна ровно одна из них, а вторая
    // так и осталась бы висеть с наблюдателями и, для видео, с декодером.
    let stills = null;
    let clip = null;
    // Ручка открытого полноэкранного окна — ровно одно на ноду — и чья шторка в нём.
    let fullscreen = null;
    let fullscreenOf = null;

    /**
     * Полный экран для пары кадров (просьба владельца 15.10.2026): кнопка в
     * углу картинки и двойной щелчок по ней. У видео кнопка была всегда, а
     * картинки — как раз то, что разглядывают в деталях, — смотрелись только в
     * окошке ноды.
     *
     * ⚠️ pointerdown на кнопке гасится: шторка тянется за ВСЮ картинку, и без
     * этого нажатие на кнопку сначала дёргало разрез под курсор.
     */
    function addStillsFullscreen(view) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "ts-ui-btn ts-ui-btn--icon ts-cmp__expand";
        button.title = t.fullscreen;
        button.setAttribute("aria-label", t.fullscreen);
        button.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4h6v2H6v4H4zm10 0h6v6h-2V6h-4zM4 14h2v4h4v2H4zm14 0h2v6h-6v-2h4z"/></svg>';
        for (const name of ["pointerdown", "mousedown", "dblclick"]) {
            button.addEventListener(name, (event) => event.stopPropagation());
        }
        button.addEventListener("click", (event) => {
            event.stopPropagation();
            openFullscreen(view);
        });
        // В коробку кадра, а не в слот: иначе кнопка висит в углу пустого
        // поля рядом с картинкой (замерено на вертикальном кадре в ноде).
        (view.element.querySelector(".ts-cmp__box") || view.element).appendChild(button);
        view.expandButton = button;
        // Двойной щелчок по кадру — туда и обратно.
        view.element.addEventListener("dblclick", (event) => {
            event.stopPropagation();
            if (fullscreenOf === view && fullscreen?.isOpen()) fullscreen.close();
            else openFullscreen(view);
        });
    }

    // Какой payload сейчас на экране. По нему rehydrate отличает «ничего не
    // менялось» от «из workflow приехал результат»: повторный show() с новым
    // `rand` в адресе перезагрузил бы ролик и мигнул кадром.
    let shown = null;

    const clear = () => {
        slot.textContent = "";
    };

    const apply = (payload) => {
        if (!payload) return;
        shown = payload;
        node.properties ||= {};
        node.properties[PROP_PAYLOAD] = payload;

        if (payload.mode === "empty") {
            fullscreen?.close();
            clip?.teardown();
            clip = null;
            stills?.hide();
            slot.replaceChildren(idle);
            return;
        }

        if (payload.mode === "image") {
            // Если ролик показывали во весь экран, а пришли кадры — окно надо
            // закрыть: иначе в нём останется шторка от уже снесённого плеера.
            if (fullscreenOf === clip) fullscreen?.close();
            clip?.teardown();
            clip = null;
            if (!stills) {
                stills = createCompare({ before: t.before, after: t.after });
                addStillsFullscreen(stills);
            }
            // Имена сторон задаёт человек виджетами label_a / label_b, и приходят
            // они вместе с результатом. Видео-ветка их использовала всегда, а
            // картиночная показывала локализованные «A» и «B» — то есть виджеты
            // работали через раз, в зависимости от того, кадр это или пачка.
            stills.setLabels(payload.label_a, payload.label_b);
            // Новый прогон, пока кадры открыты во весь экран: показываем его
            // прямо там, а не выдёргиваем шторку из открытого окна.
            if (!(fullscreenOf === stills && fullscreen?.isOpen())) {
                clear();
                slot.appendChild(stills.element);
            }
            stills.show(
                payload.filename_a && viewUrl(payload, payload.filename_a),
                payload.filename_b && viewUrl(payload, payload.filename_b),
                payload.single_side,
            );
            return;
        }

        // Пришла пачка, а во весь экран были кадры — то же самое в обратную сторону.
        if (fullscreenOf && fullscreenOf === stills) fullscreen?.close();
        if (!clip) {
            clip = createVideoCompare(t);
            clip.expandButton.addEventListener("click", () => openFullscreen(clip));
        }
        if (!(fullscreenOf === clip && fullscreen?.isOpen())) {
            clear();
            slot.appendChild(clip.element);
        }
        clip.show(viewUrl(payload, payload.filename), {
            labelA: payload.label_a,
            labelB: payload.label_b,
            singleSide: payload.single_side,
        });
        clip.relayout();
    };

    /**
     * Во весь экран.
     *
     * ⚠️ Элемент ПЕРЕЕЗЖАЕТ в оверлей и возвращается обратно, а не копируется:
     * копия означала бы второй `<video>`, то есть второй декодер и ту самую
     * борьбу за видеокарту, ради которой всё сравнение и сложено в один файл.
     */
    function openFullscreen(current = clip) {
        if (!current || current.isReady?.() === false) return;
        // У пары кадров пересчитывать нечего: коробку подгоняет её собственный
        // ResizeObserver. У видео — свой relayout().
        const relayout = () => current.relayout?.();
        // ⚠️ Второй оверлей поверх первого открывать нельзя. Шторка ПЕРЕЕЗЖАЕТ
        // внутрь, то есть уехала бы из уже открытого окна в новое, а закрывать
        // пришлось бы каждое по отдельности. Замерено до правки: три нажатия на
        // кнопку разворота давали три оверлея, и крестик требовался трижды.
        if (fullscreen?.isOpen()) return;
        const host = document.createElement("div");
        // Хост занимает весь оверлей, а шторка внутри — весь хост: иначе кадр
        // остаётся размером с ноду и висит в углу пустого экрана.
        // position:relative — для пары кадров: её шторка лежит вне потока
        // (position:absolute;inset:0) и без позиционированного хозяина уехала
        // бы искать его выше по дереву, как когда-то в Nodes 2.0.
        host.style.cssText = "flex:1 1 auto;display:flex;width:100%;height:100%;position:relative;"
            + "min-width:0;min-height:0;padding:24px;box-sizing:border-box";
        // ⚠️ Без этого шторка занимает ширину СОДЕРЖИМОГО, а не экрана: замерено
        // — сцена выходила 305 px при экране 1600. В ноде её растягивает
        // правило слота, а в оверлее такого правила нет.
        if (current === stills) {
            // Пара кадров лежит вне потока и паддинг хоста не видит — отступ
            // ей задаётся напрямую. Ширину не трогаем: width:100% перебил бы
            // правый отступ, и кадр уехал бы за край.
            current.element.style.inset = "24px";
        } else {
            current.element.style.flex = "1 1 auto";
            current.element.style.width = "100%";
            current.element.style.minWidth = "0";
        }
        host.appendChild(current.element);
        fullscreenOf = current;
        fullscreen = openFullscreenOverlay(host, {
            label: t.fullscreen,
            closeTitle: t.fullscreen,
            // Кнопка разворота уезжает в оверлей вместе со шторкой. Внутри она
            // бессмысленна — мы уже во весь экран, — а нажатая открывала ещё
            // один оверлей. Оверлей прячет её на время показа и возвращает при
            // закрытии (тот же приём у TS Video Loader и Saver).
            trigger: current.expandButton,
            onOpen: relayout,
            onClose: () => {
                fullscreen = null;
                fullscreenOf = null;
                // Возвращаем как было: в ноде размер задаёт слот.
                current.element.style.flex = "";
                current.element.style.width = "";
                current.element.style.minWidth = "";
                current.element.style.inset = "";
                // Шторка могла смениться за время показа (пришёл новый прогон
                // другого вида) — старую в ноду не возвращаем.
                if (current === clip || current === stills) slot.appendChild(current.element);
                // ⚠️ Пересчитать НЕ один раз. Замерено: сразу после возврата
                // сцена ещё меряется по оверлею, и кадр оставался растянутым
                // (1450×816 вместо 300×150). Та же механика, что при открытии.
                relayout();
                requestAnimationFrame(relayout);
                setTimeout(relayout, 120);
                setTimeout(relayout, 400);
            },
        });
        // ⚠️ Место у оверлея появляется не сразу и не за один кадр: пересчитываем
        // несколько раз, пока раскладка не улеглась. Тот же приём, что у
        // holdSize() в js/_dom_widget.js, и по той же причине.
        requestAnimationFrame(relayout);
        setTimeout(relayout, 120);
        setTimeout(relayout, 400);
    }

    addResizableDomWidget(node, root, {
        name: DOM_WIDGET,
        minWidth: 360,
        minHeight: 340,
        defaultWidth: 560,
        defaultHeight: 470,
        // ⚠️ Над виджетом стоят ТРИ обычных (fps и две подписи) плюс заголовок.
        // Замерено на живом сервере: с заниженным запасом сцена сжималась
        // до 53 пикселей высоты, и сравнивать было нечего.
        chromeHeight: 118,
        onResize: () => clip?.relayout(),
    });

    // ⚠️ Ход сборки приходит событием `progress_state`, а НЕ `progress`.
    // Замерено на сокете этой сборки ComfyUI: за прогон приходит несколько
    // `progress_state` и НИ ОДНОГО `progress`. Форма:
    //   {prompt_id, nodes: {"<id>": {value, max, state: "running"|"finished"}}}
    // Старое событие оставлено для сборок, где оно ещё живо.
    const onProgressState = (event) => {
        const entry = event?.detail?.nodes?.[String(node.id)];
        if (!entry) return;
        const total = Number(entry.max || 0);
        if (entry.state === "finished" || total <= 0) {
            setProgress(null);
            return;
        }
        // ⚠️ max === 1 означает «работает / готово», а не «один процент из ста».
        // Замерено: для этой ноды ComfyUI шлёт ровно такое состояние.
        setProgress(total > 1 ? Number(entry.value || 0) / total : true);
    };
    const onProgress = (event) => {
        const detail = event?.detail || {};
        if (String(detail.node ?? "") !== String(node.id)) return;
        const total = Number(detail.max || 0);
        if (total <= 0) return;
        setProgress(Number(detail.value || 0) / total);
    };
    const onDone = (event) => {
        if (String(event?.detail?.node ?? "") !== String(node.id)) return;
        setProgress(null);
    };
    api.addEventListener("progress_state", onProgressState);
    api.addEventListener("progress", onProgress);
    api.addEventListener("executed", onDone);

    /**
     * Показать сохранённый результат, НЕ пересобирая виджет (§12.5.12).
     *
     * ⚠️ Результат прошлого прогона переживает перезагрузку страницы: файл
     * лежит в temp, а адрес — в properties ноды. Но setupCompare зовётся из
     * onNodeCreated, когда properties из workflow ещё НЕ восстановлены, — там
     * payload пуст, и после F5 или открытия сохранённого графа шторка стояла
     * пустой, хотя ts_compare_payload лежал в файле. Поэтому то же самое
     * повторяется позже: в onConfigure (properties уже на месте; сюда же
     * попадают вставка и дублирование ноды) и в loadedGraphNode.
     */
    const rehydrate = () => {
        const saved = node.properties?.[PROP_PAYLOAD];
        if (!saved || typeof saved !== "object" || saved === shown) return;
        apply(saved);
    };

    // `element` наружу НАМЕРЕННО: запросы по всему документу цепляют элементы
    // удалённых нод, и проверки начинают врать (обжигались уже дважды).
    node.__tsCompare = { apply, rehydrate, setProgress, element: root };

    const previousConfigure = node.onConfigure;
    node.onConfigure = function tsCompareConfigure(...args) {
        const result = previousConfigure?.apply(this, args);
        try {
            rehydrate();
        } catch (error) {
            console.warn("[TS Compare] could not restore the saved result", error);
        }
        return result;
    };

    const previousRemoved = node.onRemoved;
    node.onRemoved = function tsCompareRemoved(...args) {
        api.removeEventListener("progress_state", onProgressState);
        api.removeEventListener("progress", onProgress);
        api.removeEventListener("executed", onDone);
        // ⚠️ Нода удалена при открытом полном экране — окно не должно её
        // пережить: иначе в нём остаётся шторка от уже снесённого плеера.
        // Закрываем ДО teardown, чтобы onClose вернул элемент в свою ноду.
        fullscreen?.close();
        clip?.teardown();
        stills?.teardown?.();
        return previousRemoved?.apply(this, args);
    };

    // Для новой ноды и для случаев, когда properties уже на месте к моменту
    // создания (например, сборки, где configure идёт раньше).
    rehydrate();
}

app.registerExtension({
    name: EXTENSION_ID,

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            try {
                setupCompare(this);
            } catch (error) {
                console.error("[TS Compare] setup failed", error);
            }
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function tsCompareExecuted(message, ...rest) {
            const payload = message?.[UI_KEY]?.[0];
            if (payload) this.__tsCompare?.apply(payload);
            return onExecuted?.apply(this, [message, ...rest]);
        };
    },

    loadedGraphNode(node) {
        if (node?.comfyClass !== NODE_TYPE && node?.type !== NODE_TYPE) return;
        // Виджет не пересоздаём — в Nodes 2.0 это двоит шапку ноды (§12.5.12).
        // Сохранённый результат досылаем здесь: к этому хуку properties из
        // workflow уже восстановлены, а при создании ноды их ещё не было.
        if (!node.__tsCompare) setupCompare(node);
        else node.__tsCompare.rehydrate();
    },
});
