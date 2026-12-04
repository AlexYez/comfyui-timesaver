// TS Studio kit — шторка «до и после» (ui-kit layer).
//
// Апскейл — единственная операция, результат которой нельзя оценить, глядя
// только на результат: увеличенная картинка всегда выглядит нормально, пока не
// с чем сравнить. Переключаться между двумя изображениями бесполезно — глаз
// теряет место, на которое смотрел.
//
// Поэтому здесь одна картинка поверх другой и вертикальная шторка: слева то,
// что было, справа то, что стало. Обе подогнаны под один прямоугольник, так что
// точка под курсором — одна и та же точка кадра в обоих вариантах.
//
// Реализация нарочито скучная: два `<img>` в общей коробке, у верхнего
// `clip-path: inset(...)`. Никакого канваса — браузер сам масштабирует и сам
// перерисовывает, а перетаскивание шторки не стоит ни одного кадра пересборки.

import { TS_UI_CLASS, ensureThemeStyles } from "../_theme.js";
import { bindCompareZoom } from "./_compare_zoom.js";

const STYLE_ID = "ts-studio-compare-styles";

export function ensureCompareStyles() {
    ensureThemeStyles();
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
.ts-cmp{position:absolute;inset:0;display:none;align-items:center;justify-content:center;
    overflow:hidden;touch-action:none;user-select:none}
.ts-cmp.is-active{display:flex}
/* ⚠️ Размер коробки считает JS (fitBox), а не вёрстка. Раньше он вытекал из
   размеров нижней картинки, а верхняя растягивалась на него насильно
   (width/height:100%). Пока обе стороны были горизонтальными, это сходило с
   рук; на кадре 9:16 коробка выходила почти квадратной, и результат в ней
   оказывался сплющенным. Проценты от высоты, которая сама зависит от
   содержимого, браузеру решать нечем — отсюда и вся история. */
.ts-cmp__box{position:relative;line-height:0}
.ts-cmp__media,.ts-cmp__image-layer{position:absolute;inset:0;overflow:hidden}
.ts-cmp__media{background:var(--ts-checker)}
/* A saved payload can outlive its temporary files. No controls over an empty box. */
.ts-cmp:not(.is-ready) .ts-cmp__box{visibility:hidden}
/* Обе стороны лежат в одной коробке и вписываются в неё: пропорция у коробки
   уже правильная, а contain страхует случай, когда «до» и «после» сняты в
   разной пропорции — тогда будет поле, но не растяжение. */
.ts-cmp__img{position:absolute;inset:0;display:block;width:100%;height:100%;
    object-fit:contain;transform-origin:0 0;transform:var(--ts-cmp-image-transform,none)}
/* Тонкая линия разреза (просьба владельца 15.10.2026: «потоньше, изящнее»).
   Было 2 px белого с чёрной обводкой в 1 px — линия читалась толще, чем она
   есть, и закрывала сами пиксели на стыке. Теперь 1 px и мягкая тень: на
   светлом кадре линию держит тень, на тёмном — сама линия. Поверх
   пользовательской картинки, поэтому не токен темы. */
.ts-cmp__handle{position:absolute;top:0;bottom:0;width:1px;margin-left:-.5px;cursor:ew-resize;
    background:rgba(255,255,255,.88);
    box-shadow:0 0 0 .5px rgba(0,0,0,.18),0 0 6px rgba(0,0,0,.35)}
/* Ручка — маленький полупрозрачный кружок с размытием под ним: заметна, но не
   заслоняет кадр, как прежний сплошной круг в 32 px. Стрелки нарисованы
   SVG, а не текстовым глифом: глиф садится на базовую линию шрифта и
   никогда не стоит ровно по центру круга. */
.ts-cmp__grip{position:absolute;top:50%;left:50%;width:24px;height:24px;
    transform:translate(-50%,-50%);border-radius:50%;
    background:color-mix(in srgb,var(--ts-elevated) 62%,transparent);
    -webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px);
    border:1px solid rgba(255,255,255,.5);
    box-shadow:0 1px 4px rgba(0,0,0,.35);color:rgba(255,255,255,.95);
    display:flex;align-items:center;justify-content:center;
    transition:transform .12s ease,background .12s ease}
.ts-cmp:hover .ts-cmp__grip,.ts-cmpv__stage:hover .ts-cmp__grip{
    transform:translate(-50%,-50%) scale(1.08);
    background:color-mix(in srgb,var(--ts-elevated) 80%,transparent)}
.ts-cmp__grip svg{display:block}
.ts-cmp__taglayer{position:absolute;inset:0;pointer-events:none}
/* Подписи лежат поверх пользовательской картинки. Подложки под ними нет —
   она резала кадр чёрной полосой; вместо неё тень, которая держит контраст и
   на белом небе, и на чёрной тени. Цвет по той же причине не токен темы. */
.ts-cmp__tag{position:absolute;top:12px;font-size:20px;font-weight:700;
    letter-spacing:.06em;text-transform:uppercase;color:#fff;
    text-shadow:0 1px 3px rgba(0,0,0,.9),0 0 14px rgba(0,0,0,.55);
    pointer-events:none}
.ts-cmp__tag--before{left:14px}
.ts-cmp__tag--after{right:14px}
`;
    document.head.appendChild(style);
}

/**
 * Разделительная полоса сравнения с кружком-ручкой посередине.
 *
 * Вынесена отдельно, потому что шторок в паке ДВЕ: эта, по паре кадров, и
 * видеошторка в `js/utils/_compare_video.js`. Раньше у видео была своя полоса
 * без ручки, и одна и та же нода TS Compare выглядела по-разному в зависимости
 * от того, кадры пришли или пачка. Вид задаётся здесь один раз.
 *
 * Позицию ставит вызывающий (`left`, а у видео ещё `top`/`height` — полоса
 * обязана идти по кадру, а не по всей сцене с полями). `margin-left:-1px`
 * в стиле центрирует двухточечную линию на самом разрезе.
 *
 * ⚠️ Перехватывать события на ручке не нужно и нельзя: тянут обе шторки за
 * контейнер, а нажатие на кружок всплывает к нему само.
 *
 * @returns {HTMLElement} готовая полоса с ручкой внутри
 */
export function createCompareHandle() {
    ensureCompareStyles();
    const handle = document.createElement("div");
    handle.className = "ts-cmp__handle";
    const grip = document.createElement("div");
    grip.className = "ts-cmp__grip";
    grip.innerHTML = '<svg viewBox="0 0 20 12" width="14" height="9" fill="none"'
        + ' stroke="currentColor" stroke-width="1.5" stroke-linecap="round"'
        + ' stroke-linejoin="round"><path d="M7 2.5 3.5 6 7 9.5"/>'
        + '<path d="M13 2.5 16.5 6 13 9.5"/></svg>';
    handle.appendChild(grip);
    return handle;
}

/**
 * @param {object} strings {before, after, hint}
 * @returns {{element: HTMLElement, show: Function, hide: Function, isActive: Function}}
 */
export function createCompare(strings = {}) {
    ensureCompareStyles();
    const element = document.createElement("div");
    element.className = `${TS_UI_CLASS} ts-cmp`;

    const box = document.createElement("div");
    box.className = "ts-cmp__box";
    const media = document.createElement("div");
    media.className = "ts-cmp__media";
    const before = document.createElement("img");
    before.className = "ts-cmp__img ts-cmp__img--before";
    before.alt = "";
    const after = document.createElement("img");
    after.className = "ts-cmp__img ts-cmp__img--after";
    after.alt = "";
    const beforeLayer = document.createElement("div");
    beforeLayer.className = "ts-cmp__image-layer";
    beforeLayer.appendChild(before);
    const afterLayer = document.createElement("div");
    afterLayer.className = "ts-cmp__image-layer";
    afterLayer.appendChild(after);
    media.append(beforeLayer, afterLayer);
    const handle = createCompareHandle();
    const tagBefore = document.createElement("div");
    tagBefore.className = "ts-cmp__tag ts-cmp__tag--before";
    tagBefore.textContent = strings.before || "before";
    const tagAfter = document.createElement("div");
    tagAfter.className = "ts-cmp__tag ts-cmp__tag--after";
    tagAfter.textContent = strings.after || "after";
    // Подписи лежат в собственных слоях во всю ширину коробки: только так
    // проценты обрезки совпадают с положением шторки, а не отмеряются от
    // ширины самой надписи.
    const tagLayerBefore = document.createElement("div");
    tagLayerBefore.className = "ts-cmp__taglayer";
    tagLayerBefore.appendChild(tagBefore);
    const tagLayerAfter = document.createElement("div");
    tagLayerAfter.className = "ts-cmp__taglayer";
    tagLayerAfter.appendChild(tagAfter);
    box.append(media, handle, tagLayerBefore, tagLayerAfter);
    element.appendChild(box);

    let split = 0.5;
    let activeImages = [before, after];
    const isReady = () => element.classList.contains("is-ready");
    const zoom = bindCompareZoom(box, box, isReady, paintZoom);

    function paintZoom() {
        const { x, y, scale } = zoom.view;
        if (scale === 1) media.style.removeProperty("--ts-cmp-image-transform");
        else media.style.setProperty("--ts-cmp-image-transform",
            `translate(${-x * scale * 100}%, ${-y * scale * 100}%) scale(${scale})`);
    }

    /**
     * Вписать коробку в область по пропорции результата.
     *
     * Считается по `clientWidth/clientHeight` области: они не зависят от
     * масштаба сцены, в отличие от `getBoundingClientRect` (§12.5.3).
     * Пропорцию задаёт «после» — судят по результату; «до» вписывается в ту
     * же рамку.
     */
    function fitBox() {
        const width = element.clientWidth;
        const height = element.clientHeight;
        const natural = (after.naturalWidth > 0 && after.naturalHeight > 0)
            ? after.naturalWidth / after.naturalHeight
            : ((before.naturalWidth > 0 && before.naturalHeight > 0)
                ? before.naturalWidth / before.naturalHeight : 0);
        if (!(width > 0 && height > 0 && natural > 0)) return;
        let boxW = width;
        let boxH = width / natural;
        if (boxH > height) { boxH = height; boxW = height * natural; }
        // Целые пиксели: дробная ширина оставляет по краю полупрозрачный шов.
        box.style.width = `${Math.round(boxW)}px`;
        box.style.height = `${Math.round(boxH)}px`;
    }

    // Размер известен только после загрузки, а область меняется вместе с окном
    // и панелями — поэтому оба повода пересчитать.
    function syncReady() {
        const ready = activeImages.every((image) =>
            image.complete && image.naturalWidth > 0 && image.naturalHeight > 0);
        element.classList.toggle("is-ready", ready);
        fitBox();
    }
    for (const image of [before, after]) {
        image.addEventListener("load", syncReady);
        image.addEventListener("error", syncReady);
    }
    const resizeWatch = typeof ResizeObserver === "function"
        ? new ResizeObserver(() => fitBox()) : null;
    resizeWatch?.observe(element);

    function paint() {
        if (activeImages.length === 1) {
            beforeLayer.style.removeProperty("clip-path");
            afterLayer.style.removeProperty("clip-path");
            return;
        }
        const pct = (split * 100).toFixed(2);
        const rest = (100 - split * 100).toFixed(2);
        // Clip both sides, so transparent B cannot reveal image A underneath.
        beforeLayer.style.clipPath = `inset(0 ${rest}% 0 0)`;
        afterLayer.style.clipPath = `inset(0 0 0 ${pct}%)`;
        handle.style.left = `${pct}%`;
        // Подписи живут в своих половинах и режутся той же линией. Утащил
        // шторку до упора влево — «до» исчезло вместе со своей половиной, и
        // сразу видно, что на экране только результат.
        tagLayerBefore.style.clipPath = `inset(0 ${rest}% 0 0)`;
        tagLayerAfter.style.clipPath = `inset(0 0 0 ${pct}%)`;
    }

    function setFromClientX(clientX) {
        const rect = box.getBoundingClientRect();
        if (rect.width <= 0) return;
        split = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
        paint();
    }

    // Тянуть можно за всю картинку, а не только за саму полоску: попадать
    // мышью в два пикселя — работа, которой человек не подписывался.
    let dragging = false;
    element.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || activeImages.length === 1) return;
        dragging = true;
        try { element.setPointerCapture(event.pointerId); } catch { /* ничего */ }
        setFromClientX(event.clientX);
    });
    element.addEventListener("pointermove", (event) => {
        if (!dragging) return;
        // Кнопка — источник правды, как и у кисти: потерянный pointerup не
        // должен оставлять шторку приклеенной к курсору.
        if ((event.buttons & 1) === 0) { dragging = false; return; }
        setFromClientX(event.clientX);
    });
    const stop = () => { dragging = false; };
    element.addEventListener("pointerup", stop);
    element.addEventListener("pointercancel", stop);
    element.addEventListener("lostpointercapture", stop);
    window.addEventListener("blur", stop);

    return {
        element,
        /**
         * Показать пару для сравнения или один кадр для просмотра.
         *
         * @param {string} beforeUrl исходник
         * @param {string} afterUrl результат
         * @param {"a"|"b"} [singleSide] сторона одиночного кадра
         */
        show(beforeUrl, afterUrl, singleSide) {
            if ((!beforeUrl && singleSide !== "b") || (!afterUrl && singleSide !== "a")) return false;
            element.classList.remove("is-ready");
            activeImages = [];
            for (const [image, url] of [[before, beforeUrl], [after, afterUrl]]) {
                if (url) {
                    activeImages.push(image);
                    image.src = url;
                } else {
                    image.removeAttribute("src");
                }
            }
            dragging = false;
            const single = activeImages.length === 1;
            beforeLayer.hidden = !beforeUrl;
            afterLayer.hidden = !afterUrl;
            handle.hidden = single;
            tagLayerBefore.hidden = single;
            tagLayerAfter.hidden = single;
            split = 0.5;
            zoom.reset();
            paintZoom();
            paint();
            element.classList.add("is-active");
            // Показались — значит область наконец имеет размер: до этого
            // `clientWidth` у скрытого блока равен нулю, и считать было нечего.
            fitBox();
            syncReady();
            return true;
        },
        hide() {
            element.classList.remove("is-active");
            element.classList.remove("is-ready");
            before.removeAttribute("src");
            after.removeAttribute("src");
        },
        /**
         * Переименовать стороны уже созданной шторки.
         *
         * Нужна там, где имена приходят не при сборке интерфейса, а вместе с
         * результатом прогона (у TS Compare это виджеты label_a / label_b).
         * Шторка создаётся один раз и переиспользуется, поэтому задать подписи
         * только в createCompare() недостаточно.
         *
         * @param {string} [beforeLabel] имя левой стороны
         * @param {string} [afterLabel] имя правой стороны
         */
        setLabels(beforeLabel, afterLabel) {
            if (beforeLabel) tagBefore.textContent = String(beforeLabel);
            if (afterLabel) tagAfter.textContent = String(afterLabel);
        },
        isActive: () => element.classList.contains("is-active"),
        isReady,
        /**
         * Пересчитать коробку под текущую область.
         *
         * ⚠️ ResizeObserver сам этого не делает при ПЕРЕЕЗДЕ элемента в другое
         * место документа (полный экран TS Compare): замерено — шторка в
         * оверлее 1024×678, а коробка с кадром осталась размером с ноду,
         * 257×193. Тот, кто переносит шторку, зовёт relayout() явно.
         */
        relayout: () => fitBox(),
        teardown: () => {
            zoom.teardown();
            window.removeEventListener("blur", stop);
            resizeWatch?.disconnect();
        },
    };
}
