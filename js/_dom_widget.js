// Shared DOM-widget mounting for TS nodes that host their own resizable UI.
//
// Every such node needs the SAME sizing plumbing, and getting it wrong is the
// pack's most repeated bug: measuring getBoundingClientRect() (viewport pixels,
// scaled by canvas zoom) and writing it back into layout pixels skews the UI at
// any zoom other than 1 (CLAUDE.md §12.5.3), and the Nodes 1.0 vs Nodes 2.0
// (Vue / DOMWidgetImpl) renderers size DOM widgets through DIFFERENT hooks
// (§12.5.1). This module encodes the one correct approach once so a node just
// hands over its element and its bounds.
//
// The rule it enforces: NO JavaScript geometry. Heights come from node.size
// (graph units == layout pixels, zoom-independent) via computeSize in the
// legacy renderer and getMinHeight/getMaxHeight in Vue; the element's own CSS
// flexbox fills whatever slot it is granted. Because the sizing never reads
// rendered rects, canvas zoom cannot distort it.

import { app } from "/scripts/app.js";

/**
 * True when the DOMWidgetImpl (Nodes 2.0) widget implementation is present.
 *
 * NOTE: this deliberately keys off the CLASS, which exists in every modern build
 * even when Vue nodes are toggled OFF — so it is effectively always true today,
 * and this helper's DOM widgets ALWAYS take the getMinHeight/getMaxHeight path.
 * That is intentional and load-bearing: those bounds size the pane correctly in
 * BOTH the Vue and the classic canvas renderers for helper users. The computeSize
 * branch below is legacy (pre-DOMWidgetImpl) and would fight node.size in a
 * feedback loop if it ever ran, so we must NOT switch this to read the
 * Comfy.VueNodes.Enabled setting here.
 *
 * The audio nodes used to be the exception — they mounted their own computeSize
 * "for the classic renderer". Once DOMWidgetImpl started serving classic nodes
 * too, that assignment became the cause of unbounded downward growth while the
 * user narrowed the node (measured: 880->500 grew it 420->660). They now take
 * the same bounds-only path as everyone else; do not reintroduce the exception.
 */
export function isNodesV2() {
    if (typeof window === "undefined") return false;
    return Boolean(window.comfyAPI?.domWidget?.DOMWidgetImpl);
}

function clamp(value, min) {
    const n = Number(value);
    return Number.isFinite(n) ? Math.max(n, min) : min;
}

/**
 * Find a node's widget by name — INCLUDING widgets the pack has hidden by
 * removing them from node.widgets (see hideWidget). Node code must use this
 * instead of node.widgets.find() so reads/writes of hidden state still work.
 *
 * @param {object} node LiteGraph node.
 * @param {string} name Widget name.
 * @returns {object|null}
 */
export function getWidget(node, name) {
    const live = node?.widgets?.find((w) => w?.name === name);
    if (live) return live;
    return node?._tsHiddenWidgets?.[name] || null;
}

// Wrap app.graphToPrompt ONCE so the values of widgets we removed from
// node.widgets (to kill the Nodes 2.0 phantom rows) are injected back into each
// node's prompt inputs. The value is read from the stashed widget itself — it
// stays live because the node's setValue path still finds it via getWidget().
// Without this, removed widgets would silently drop to their Python defaults.
let promptInjectorInstalled = false;
function installPromptInjector() {
    if (promptInjectorInstalled || !app || typeof app.graphToPrompt !== "function") return;
    promptInjectorInstalled = true;
    const original = app.graphToPrompt.bind(app);
    app.graphToPrompt = async function tsGraphToPrompt(...args) {
        const result = await original(...args);
        try {
            // app.graph can be the currently opened subgraph. Execution starts
            // at the supplied graph (or root), with instance-qualified IDs.
            const graph = args[0] ?? app.rootGraph ?? app.graph;
            const executableNodes = new Map();
            const nodes = [];
            for (const node of graph?._nodes || []) {
                if (node.isSubgraphNode?.()) {
                    nodes.push(...node.getInnerNodes(executableNodes));
                } else {
                    nodes.push({ node, id: String(node.id) });
                }
            }
            for (const { node, id } of nodes) {
                const stash = node?._tsHiddenWidgets;
                const entry = result?.output?.[String(id)];
                if (!stash || !entry?.inputs) continue;
                for (const name of Object.keys(stash)) {
                    // Never clobber a real wired connection to this input.
                    if (entry.inputs[name] === undefined) {
                        const value = stash[name]?.value;
                        if (value !== undefined) entry.inputs[name] = value;
                    }
                }
            }
        } catch (err) {
            console.warn("[TS DomWidget] prompt injection failed", err);
        }
        return result;
    };
}

// Keep stashed widget values and node.properties in sync across the two events
// that matter once a widget is out of node.widgets:
//   • onSerialize (SAVE): copy each stashed widget's live value into the node's
//     serialized properties so it survives save/reload (widgets_values no longer
//     carries it). onSerialize runs after LiteGraph populated `o`, so write into
//     o.properties directly.
//   • onConfigure (RELOAD): properties are restored AFTER onNodeCreated, so the
//     value hideWidget seeded at creation is stale. Re-seed each stashed widget
//     from the freshly restored properties here, before the node's own
//     onConfigure (e.g. SuperPrompt's syncUiFromWidgets) reads it.
/** Widgets that occupy a slot in the positional `widgets_values` array. */
function isSerializableWidget(widget) {
    if (!widget) return false;
    if (widget.options?.serialize === false) return false;
    if (widget.serialize === false) return false;
    return true;
}

/**
 * The value kind a widget accepts, from its STABLE LiteGraph type.
 *
 * Deliberately not `typeof widget.value`: by the time onConfigure runs the
 * value may already be a mis-shifted one of the wrong type, which is exactly
 * what we are trying to detect.
 */
function expectedKind(widget) {
    const type = String(widget?.type || "").toLowerCase();
    if (type === "number" || type === "slider") return "number";
    if (type === "toggle" || type === "boolean") return "boolean";
    if (type === "combo") return "combo";
    if (type === "text" || type === "string" || type === "customtext" || type === "textarea") return "string";
    return "unknown";
}

function widgetAccepts(widget, value) {
    switch (expectedKind(widget)) {
        case "number": return typeof value === "number";
        case "boolean": return typeof value === "boolean";
        case "string": return typeof value === "string";
        case "combo": {
            const values = widget?.options?.values;
            if (Array.isArray(values) && values.length) return values.includes(value);
            return typeof value === "string";
        }
        default: return false; // unknown: neutral, scores for no layout
    }
}

/**
 * A value this widget can NEVER hold: a non-number in a number/slider, a
 * non-boolean in a toggle. Strings and combos are not judged here — a string
 * accepts anything, and a combo may legitimately carry a value its list lacks
 * (a model file the machine does not have).
 */
function hardMismatch(widget, value) {
    const kind = expectedKind(widget);
    if (kind === "number") return typeof value !== "number";
    if (kind === "boolean") return typeof value !== "boolean";
    return false;
}

/** Does the positional array put an impossible value into the CURRENT layout? */
function currentLayoutConflicts(node, names, values) {
    const limit = Math.min(names.length, values.length);
    for (let i = 0; i < limit; i += 1) {
        const widget = resolveWidget(node, names[i]);
        if (!widget || !isSerializableWidget(widget)) continue;
        // ⚠️ Пустая строка — это слот DOM-виджета, а не старый формат. Замерено
        // 05.10.2026 на TS Ideogram Designer: вход `bigger_model`, добавленный в
        // конец схемы, занял в старом сейве слот DOM-виджета (`""`), и этот `""`
        // в галочке считался «невозможным значением» → массив раскладывался по
        // старому порядку → `mode` получал `""` и нода возвращалась в
        // «Дизайнер» после каждого переключения вкладки (и `design_json`
        // тоже затирался). Невозможное значение в галочке чинит
        // resetImpossibleValues ниже.
        if (values[i] === "" || values[i] === null) continue;
        if (hardMismatch(widget, values[i])) return true;
    }
    return false;
}

function resolveWidget(node, name) {
    return node?.widgets?.find((w) => w?.name === name) || node?._tsHiddenWidgets?.[name] || null;
}

/**
 * How well a positional value array fits a candidate widget layout.
 *
 * DOM widgets are skipped: they carry no meaningful value and appear in only
 * one of the two layouts, so counting them would bias the comparison.
 */
function layoutFitScore(node, names, values) {
    let score = 0;
    const limit = Math.min(names.length, values.length);
    for (let i = 0; i < limit; i += 1) {
        const widget = resolveWidget(node, names[i]);
        if (!widget || !isSerializableWidget(widget)) continue;
        if (widgetAccepts(widget, values[i])) score += 1;
    }
    return score;
}

/**
 * Re-apply a workflow saved BEFORE this module started removing hidden widgets.
 *
 * LiteGraph serialises widget values POSITIONALLY (`widgets_values` is a plain
 * array, one slot per serialisable widget, in node.widgets order). Older builds
 * hid state-carrier widgets with `widget.hidden = true`, which KEPT them in
 * node.widgets — so their values are in that array. Now hideWidget removes them
 * (the only way to kill the Vue phantom row), which makes the array one slot
 * shorter than the save: LiteGraph then shifts every value into the wrong
 * widget and the hidden ones silently fall back to their Python defaults.
 * (Symptom users hit: TS Resolution Selector always emitting a square, because
 * `aspect_ratio` kept its "1:1" default while `resolution` got "16:9".)
 *
 * `node._tsWidgetOrder` records the ORIGINAL order captured before the first
 * removal, so a legacy array can be mapped back by name.
 *
 * Telling the two formats apart by LENGTH does not work, in either direction:
 *  - LiteGraph pushes a slot for EVERY widget including the node's own DOM
 *    widget, so a current save can be exactly as long as a legacy one.
 *  - A legacy array can be SHORTER than the original order: the pack appends
 *    new inputs at the end of a schema (that is the rule that keeps positional
 *    saves valid), so a workflow saved before such an addition has one slot
 *    fewer per added input. TS Files Downloader gained `integrity_mode` that
 *    way, and every workflow saved before it lost its whole model list to the
 *    schema default — the node would have downloaded the wrong files.
 * Instead both candidate layouts are scored by how well the values fit each
 * widget's declared type, and the array is only remapped when the original
 * layout fits better. A modern workflow always fits its own layout best, so it
 * is never touched; a tie (ambiguous) also leaves the data alone. Values past
 * the end of a short array simply keep the defaults hideWidget seeded.
 *
 * @param {object} node LiteGraph node.
 * @param {object} info Serialized node data passed to onConfigure.
 */
function restoreLegacyWidgetValues(node, info) {
    const order = node?._tsWidgetOrder;
    const stash = node?._tsHiddenWidgets;
    if (!Array.isArray(order) || !stash) return;
    const values = info?.widgets_values;
    // Object-keyed saves address widgets by name and cannot shift.
    if (!Array.isArray(values) || !values.length) return;

    // ⚠️ САМЫЙ НАДЁЖНЫЙ признак формата — не счёт совпадений по типам, а факт:
    // несёт ли сохранение наши properties. Их пишет только onSerialize ниже,
    // то есть они есть РОВНО в сейвах, сделанных после перехода на удаление
    // виджетов. Для такого сейва позиционный массив разбирать нечего — верные
    // значения уже лежат по именам.
    //
    // Замерено на TS Song Creator: два скрытых STRING-виджета и один видимый
    // combo дают счёт 2:1 в пользу «старой» раскладки ВСЕГДА (строка принимает
    // любое значение), и текст песни после перезагрузки заменялся именем
    // пресета. Счёт по типам такую пару в принципе не различает.
    //
    // ⚠️⚠️ Но признак не окончательный. TS Resolution Selector писал
    // `aspect_ratio` в properties И ДО перехода, так что его старые графы несут
    // и свойство, и старый позиционный массив `["16:9", 1.5, "0:0", …]`. Для них
    // короткий выход оставлял «16:9» в числовом `resolution`, и очередь падала с
    // «couldn't be converted to FLOAT» (жалоба 30.09.2026; у владельца так
    // сохранены 13 графов). Поэтому свойство решает только тогда, когда массив
    // ЛОЖИТСЯ на нынешнюю раскладку без невозможных значений. Song Creator это
    // не задевает: его строковые поля принимают что угодно, конфликта нет.
    const currentWidgets = node.widgets || [];
    const currentNames = currentWidgets.map((w) => w?.name);
    const savedProperties = info?.properties;
    if (savedProperties && Object.keys(stash).some(
            (name) => savedProperties[name] !== undefined)
            && !currentLayoutConflicts(node, currentNames, values)) {
        return;
    }

    const legacyScore = layoutFitScore(node, order, values);
    const currentScore = layoutFitScore(node, currentNames, values);

    if (values.length > currentWidgets.length) {
        // More slots than the current layout can hold: a legacy save, unless
        // the values still fit the current layout better.
        if (legacyScore < currentScore) return;
    } else {
        // As long as the current layout or shorter: either a current-format
        // save (whose slots may include the DOM widget, and whose real values
        // already sit in node.properties) or a legacy save from before the
        // schema grew. Only a strict type-fit win proves the old layout. When
        // the current layout has no scoreable widget at all (every widget is
        // hidden, so the only slot belongs to the DOM widget) the comparison
        // is meaningless — leave the data alone.
        const scoreableCurrent = currentWidgets.filter(isSerializableWidget).length;
        if (!scoreableCurrent || legacyScore <= currentScore) return;
    }

    for (let i = 0; i < values.length; i += 1) {
        const name = order[i];
        const value = values[i];
        if (!name || value === undefined) continue;
        const widget = node.widgets?.find((w) => w?.name === name) || stash[name];
        if (!widget) continue;
        // Слот, который в старой раскладке принадлежал другому виджету (чаще
        // всего DOM-виджету со своим ""), не кладём в число или галочку: пусть
        // поле останется со значением по умолчанию, а не с мусором.
        if (hardMismatch(widget, value)) continue;
        try {
            widget.value = value;
        } catch {
            continue; // non-writable widget — leave it alone
        }
        if (stash[name]) {
            // Mirror to properties too: hideWidget seeded them with the default
            // at creation, and the re-seed below would otherwise clobber us.
            node.properties = node.properties || {};
            node.properties[name] = value;
        }
    }
}

/** The schema default of an input, from the node definition ComfyUI registered. */
function schemaDefault(node, name) {
    const input = node?.constructor?.nodeData?.input || {};
    const spec = input.required?.[name] || input.optional?.[name];
    return Array.isArray(spec) ? spec[1]?.default : undefined;
}

/**
 * A visible widget left holding a value it can never hold — "" in a toggle,
 * text in a number — goes back to its schema default.
 *
 * ⚠️ How it happens: an input appended to a schema takes, in a graph saved
 * before the addition, the slot that belonged to the DOM widget, and LiteGraph
 * writes that "" into it. The backend would read the toggle as False.
 */
function resetImpossibleValues(node) {
    for (const widget of node?.widgets || []) {
        if (!isSerializableWidget(widget) || !hardMismatch(widget, widget.value)) continue;
        const fallback = schemaDefault(node, widget.name);
        if (fallback === undefined || hardMismatch(widget, fallback)) continue;
        try {
            widget.value = fallback;
        } catch {
            /* non-writable — leave it alone */
        }
    }
}

function installNodeHooks(node) {
    if (node._tsNodeHooksInstalled) return;
    node._tsNodeHooksInstalled = true;

    const prevSerialize = node.onSerialize;
    node.onSerialize = function tsOnSerialize(o) {
        const result = prevSerialize?.apply(this, arguments);
        try {
            const stash = node._tsHiddenWidgets;
            if (stash) {
                node.properties = node.properties || {};
                if (o) o.properties = o.properties || {};
                for (const name of Object.keys(stash)) {
                    const value = stash[name]?.value;
                    if (value === undefined) continue;
                    node.properties[name] = value;
                    if (o?.properties) o.properties[name] = value;
                }
            }
        } catch (err) {
            console.warn("[TS DomWidget] serialize sync failed", err);
        }
        return result;
    };

    const prevConfigure = node.onConfigure;
    node.onConfigure = function tsOnConfigure(info) {
        // FIRST: repair a pre-removal (legacy) widgets_values array, so the
        // node's own onConfigure below already reads correct values.
        try {
            restoreLegacyWidgetValues(node, info);
        } catch (err) {
            console.warn("[TS DomWidget] legacy widget restore failed", err);
        }
        const result = prevConfigure?.apply(this, arguments);
        try {
            resetImpossibleValues(node);
        } catch (err) {
            console.warn("[TS DomWidget] impossible value reset failed", err);
        }
        try {
            const stash = node._tsHiddenWidgets;
            if (stash && node.properties) {
                for (const name of Object.keys(stash)) {
                    const value = node.properties[name];
                    if (value === undefined || value === null || value === "") continue;
                    try { stash[name].value = value; } catch { /* non-writable */ }
                }
            }
        } catch (err) {
            console.warn("[TS DomWidget] configure re-seed failed", err);
        }
        try {
            for (const name of Object.keys(node._tsKeptInputs || {})) ensurePlainInput(node, name);
        } catch (err) {
            console.warn("[TS DomWidget] kept input restore failed", err);
        }
        return result;
    };
}

/**
 * Make sure a hidden widget's value still has a plain, wireable input socket.
 *
 * Adds the slot when it is missing (a workflow saved while hideWidget still
 * removed it) and strips the `widget` link from an existing one (see hideWidget
 * for why a widget-input slot without its widget is invisible). The slot keeps
 * its index, so links pointing at it stay valid.
 *
 * @param {object} node LiteGraph node.
 * @param {string} name Input name.
 */
function ensurePlainInput(node, name) {
    if (!node) return;
    const type = node._tsKeptInputs?.[name] || "*";
    const slot = (node.inputs || []).find((i) => i?.name === name);
    if (!slot) {
        if (typeof node.addInput === "function") node.addInput(name, type);
        return;
    }
    if (slot.widget !== undefined) {
        try { delete slot.widget; } catch { /* non-configurable */ }
        if (slot.widget !== undefined) slot.widget = undefined;
    }
}

/**
 * Hide a native widget whose value a node's own DOM UI manages.
 *
 * This is the pack's ONE correct way to hide a state-carrier widget — every TS
 * GUI node uses it, so this whole class of bug cannot recur per node.
 *
 * WHY REMOVAL, not type="hidden": in Nodes 2.0 (Vue) the node body is a CSS grid
 * that renders ONE row per entry in node.widgets. A widget marked hidden (or even
 * type="hidden") is NOT dropped from that grid — it renders an empty row whose
 * track ABSORBS the node's spare height. So on resize the empty gap grew instead
 * of the node's own UI (the exact bug users hit: "растягивается пустота, а не
 * окно"). getLayoutWidgets filters hidden for the HEIGHT calc, but the render
 * list does not, and there is no widget flag that removes the row. The only
 * reliable fix is to take the widget out of node.widgets entirely.
 *
 * Removal would normally break two things; both are handled here:
 *  - Value read/write: the widget object is stashed on node._tsHiddenWidgets and
 *    getWidget() (this module) still finds it. Its `value` is redefined to mirror
 *    to node.properties, so every write survives and can be re-injected.
 *  - Serialisation: node.properties is saved with the node (workflow save) and
 *    the prompt injector (installPromptInjector) puts the value back into the
 *    node's prompt inputs at queue time. Verified across save/reload + execute.
 *
 * Also removes the widget's converted-input SLOT (unconnected only) so no socket
 * row remains either — unless `options.keepInput` is set: then the slot stays
 * as a PLAIN input socket, so the value can still be fed by a wire.
 *
 * ⚠️ keepInput strips the slot's `widget` link on purpose. A widget-input slot
 * is laid out by its widget: the classic canvas neither measures nor positions
 * it while the widget is missing from node.widgets (and it is drawn only on
 * hover), so a new node would show no socket at all. A plain slot is laid out
 * like any other input in both renderers. It is re-applied after every
 * configure (a workflow saved without the slot gets it back; one saved with
 * the widget link loses it again), because configure replaces node.inputs.
 *
 * @param {object} node LiteGraph node.
 * @param {string} name Widget/input name to hide.
 * @param {{keepInput?: boolean}} [options] keepInput — keep a wireable socket.
 */
export function hideWidget(node, name, options = {}) {
    const keepInput = Boolean(options?.keepInput);
    installPromptInjector();
    const widget = (node?.widgets || []).find((w) => w?.name === name);
    if (widget) {
        // Snapshot the widget order BEFORE the first removal. This is the layout
        // every previously saved workflow used for its positional
        // `widgets_values`, and restoreLegacyWidgetValues() maps them back by it.
        if (!node._tsWidgetOrder) {
            node._tsWidgetOrder = (node.widgets || [])
                .filter(isSerializableWidget)
                .map((w) => w.name);
        }
        // The native multiline setter can register a Vue control on every
        // write, even after removal. Keep its value off the retired textarea.
        if (widget.type === "customtext" && widget.element?.tagName === "TEXTAREA" && widget.options) {
            let value = widget.value;
            widget.options.getValue = () => value;
            widget.options.setValue = (next) => { value = String(next ?? ""); };
        }
        node.properties = node.properties || {};
        // Restore the value from properties when present (widgets_values dropped
        // it on reload because the widget was removed before save); otherwise
        // seed properties from the widget's current value. The stashed widget
        // then carries the live value — the node's setValue path keeps it in
        // sync, and onSerialize mirrors it back to properties at save time.
        const persisted = node.properties[name];
        if (persisted !== undefined && persisted !== null && persisted !== "") {
            try { widget.value = persisted; } catch { /* non-writable — ignore */ }
        } else {
            node.properties[name] = widget.value;
        }
        widget.hidden = true;
        widget.serialize = true;
        // Keep the execution value, then detach the widget from the renderer.
        node._tsHiddenWidgets = node._tsHiddenWidgets || {};
        node._tsHiddenWidgets[name] = widget;
        if (typeof node.removeWidget === "function") {
            // Nodes 2.0 also keeps a widget registry. Splicing the legacy array
            // leaves the registered control visible over our custom editor.
            node.removeWidget(widget);
        } else {
            const index = node.widgets.indexOf(widget);
            if (index >= 0) node.widgets.splice(index, 1);
        }
        installNodeHooks(node);
    }
    if (keepInput) {
        if (!node) return;
        node._tsKeptInputs = node._tsKeptInputs || {};
        const existing = (node.inputs || []).find((i) => i?.name === name);
        node._tsKeptInputs[name] = String(existing?.type || node._tsKeptInputs[name] || "*");
        ensurePlainInput(node, name);
        return;
    }
    if (Array.isArray(node?.inputs)) {
        const idx = node.inputs.findIndex((i) => i?.name === name);
        if (idx >= 0 && node.inputs[idx] && !node.inputs[idx].link) {
            // removeInput(), not splice(): every link stores the INDEX of the
            // input it lands on, and LiteGraph renumbers those links when a slot
            // is removed through the API. A bare splice left the links of every
            // input after this one pointing one slot too far — a wire attached
            // to the next input silently moved to its neighbour.
            if (typeof node.removeInput === "function") {
                node.removeInput(idx);
            } else {
                node.inputs.splice(idx, 1);
            }
        }
    }
}

/**
 * Удержать за нодой размер, который ей задали.
 *
 * ⚠️ Возвращённый графом размер живёт недолго. Замерено на живом ComfyUI:
 * workflow хранит 520×640, после загрузки у ноды 520×480 (ровно её нижняя
 * граница) — раскладка пересчитывает высоту по виджетам ПОСЛЕ `configure` и
 * затирает восстановленную. У другой ноды та же механика дала не сжатие, а
 * рост: 650 превращалось в 670. Человек каждый раз открывал свой workflow с
 * чужим размером.
 *
 * Повторная установка после того, как раскладка улеглась, держится — это и
 * делается здесь. Попыток НЕСКОЛЬКО и они конечны: пересчёт случается не в один
 * момент, а бесконечная борьба с рендерером кончилась бы миганием.
 *
 * @param {object} node нода LiteGraph
 * @param {number[]} size размер, который нужно удержать
 */
function holdSize(node, size) {
    const width = Number(size?.[0]);
    const height = Number(size?.[1]);
    if (!Number.isFinite(width) || !Number.isFinite(height)) return;
    if (width <= 0 || height <= 0) return;

    const apply = () => {
        if (!node.graph) return;                       // ноду успели удалить
        const [currentWidth, currentHeight] = node.size || [];
        if (currentWidth === width && currentHeight === height) return;
        // ⚠️ Ниже собственной границы не опускаемся: раскладка всё равно вернёт
        // своё, а нода останется с обрезанным содержимым.
        const min = node.min_size || [0, 0];
        const target = [Math.max(width, min[0] || 0), Math.max(height, min[1] || 0)];
        if (typeof node.setSize === "function") node.setSize(target);
        else node.size = target;
    };

    apply();
    requestAnimationFrame(apply);
    setTimeout(apply, 120);
    setTimeout(apply, 400);
}

/** Размер из сохранённой ноды: массив или объект `{0:…,1:…}` — бывает и то, и то. */
function savedSize(info) {
    const size = info?.size;
    if (!size) return null;
    const width = Array.isArray(size) ? size[0] : size["0"];
    const height = Array.isArray(size) ? size[1] : size["1"];
    return Number.isFinite(Number(width)) && Number.isFinite(Number(height))
        ? [Number(width), Number(height)]
        : null;
}

/**
 * Mount a resizable DOM widget with correct sizing in both renderers.
 *
 * @param {object} node LiteGraph node.
 * @param {HTMLElement} element The widget's root element (its CSS should be a
 *   flex/absolute layout that fills 100% height — this helper never sets inner
 *   geometry, only the widget slot).
 * @param {object} [options]
 * @param {string} [options.name="ts_dom_widget"] Widget name.
 * @param {number} [options.minWidth=200] Lower bound for node width.
 * @param {number} [options.minHeight=200] Lower bound for node height.
 * @param {number} [options.defaultWidth] Width applied when the node has none.
 * @param {number} [options.defaultHeight] Height applied when the node has none.
 * @param {number|(() => number)} [options.chromeHeight=0] Pixels above the widget
 *   (title bar + visible stock widgets). A function is re-read on every layout —
 *   pass one when that height is only known once the node is drawn (e.g. the
 *   widget's own measured `y`): a fixed guess either clips the bottom of the UI
 *   or leaves an empty band under it.
 * @param {number} [options.minWidgetHeight=120] Lower bound for the widget's own height.
 * @param {() => void} [options.onResize] Extra callback after each resize.
 * @returns {{domWidget:object, element:HTMLElement, isV2:boolean, sanitize:() => void}}
 */
export function addResizableDomWidget(node, element, options = {}) {
    const {
        name = "ts_dom_widget",
        minWidth = 200,
        minHeight = 200,
        defaultWidth = minWidth,
        defaultHeight = minHeight,
        chromeHeight = 0,
        minWidgetHeight = 120,
        onResize,
    } = options;

    const sanitize = () => {
        const width = clamp(node.size?.[0] || defaultWidth, minWidth);
        const height = clamp(node.size?.[1] || defaultHeight, minHeight);
        node.size = [width, height];
        node.min_size = [minWidth, minHeight];
    };

    // Widget height derived from node.size — never from a measured rect.
    const chrome = () => {
        const value = typeof chromeHeight === "function" ? Number(chromeHeight()) : chromeHeight;
        return Number.isFinite(value) ? value : 0;
    };
    const widgetHeight = () =>
        Math.max(minWidgetHeight, clamp(node.size?.[1] || defaultHeight, minHeight) - chrome());

    node.resizable = true;
    sanitize();

    const isV2 = isNodesV2();
    const widgetOptions = {
        serialize: false,
        // Keep the UI visible when zoomed out — hiding it reads as the node
        // losing its content.
        hideOnZoom: false,
    };
    if (isV2) {
        // Vue distributes height between these bounds; the CSS flex column
        // absorbs it. The ceiling MUST track the node height, or a tall
        // content block makes the layout grant all of it and the node balloons
        // (the fix is keeping the scrollable region out of flow in the node's
        // own CSS — see the style selector — so its natural height is small).
        widgetOptions.getMinHeight = () => minWidgetHeight;
        widgetOptions.getMaxHeight = () => widgetHeight();
    }

    const domWidget = node.addDOMWidget(name, "div", element, widgetOptions);
    const domWidgetEl = domWidget?.element || domWidget?.el || domWidget?.container || element;
    if (domWidgetEl) {
        domWidgetEl.style.width = "100%";
        domWidgetEl.style.overflow = "hidden";
    }

    // Legacy renderer sizes the widget through computeSize; assigning it in Vue
    // would force the fixed-size branch of computeLayoutSize (§12.5.1).
    if (!isV2) {
        domWidget.computeSize = function computeSize(width) {
            const safeWidth = clamp(width || node.size?.[0] || defaultWidth, minWidth);
            return [safeWidth, widgetHeight()];
        };
    }

    const previousOnResize = node.onResize;
    const onResizeWrapped = function onResizeWrapped() {
        const result = previousOnResize?.apply(this, arguments);
        sanitize();
        onResize?.();
        return result;
    };
    node.onResize = onResizeWrapped;

    // Размер, выставленный руками, — это решение человека, и оно обязано
    // пережить и открытие workflow, и прогон очереди. Держим его в обоих
    // случаях (почему одной установки мало — в комментарии к holdSize).
    const previousConfigure = node.onConfigure;
    node.onConfigure = function tsHoldSizeOnConfigure(info) {
        const result = previousConfigure?.apply(this, arguments);
        const size = savedSize(info);
        if (size) holdSize(node, size);
        return result;
    };

    const previousExecuted = node.onExecuted;
    node.onExecuted = function tsHoldSizeOnExecuted() {
        const size = node.size ? [node.size[0], node.size[1]] : null;
        const result = previousExecuted?.apply(this, arguments);
        // Результат прогона приносит в ноду новое содержимое (видео, превью), и
        // раскладка пересчитывается заново — размер при этом не его дело.
        if (size) holdSize(node, size);
        return result;
    };

    // Nodes 2.0 grants the widget its height from the element's own min-content,
    // so the mounted element MUST have in-flow content (a flex column, a grid).
    // An element whose children are all position:absolute has zero min-content
    // and collapses to a sliver until a manual resize — give it a hidden in-flow
    // spacer of minWidgetHeight in that case (see js/ideogram/_ideogram_node.js).
    return { domWidget, element: domWidgetEl, isV2, sanitize };
}
