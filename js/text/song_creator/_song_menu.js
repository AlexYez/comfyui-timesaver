/**
 * Своё контекстное меню для поля текста песни.
 *
 * ⚠️ Меню приходится делать своим целиком, включая «копировать» и «вставить».
 * Родное меню браузера расширить нечем: добавить в него пункт нельзя никак, а
 * ради редактора ударений человек не должен терять привычные команды —
 * поэтому они здесь все.
 *
 * ⚠️ «Вставить» работает через `navigator.clipboard.readText()`, и это
 * единственный путь: `document.execCommand("paste")` браузеры отключили из
 * соображений безопасности. Чтение буфера может потребовать разрешения — если
 * его не дали, пункт честно говорит об этом, а не делает вид, что вставил.
 */

import { ensureThemeStyles } from "../../_theme.js";
import { markOverlayAbove } from "../../_fullscreen.js";

function ensureMenuStyles() {
    ensureThemeStyles();
    const id = "ts-song-menu-style";
    if (document.getElementById(id)) return;
    const style = document.createElement("style");
    style.id = id;
    style.textContent = `
.ts-song-menu{position:fixed;min-width:190px;min-height:40px;padding:4px;
    max-height:calc(100vh - 8px);overflow-y:auto;box-sizing:border-box;
    border-radius:var(--ts-radius);border:1px solid var(--ts-border);
    background:var(--ts-elevated);box-shadow:0 10px 30px rgba(0,0,0,.45);
    font-family:var(--ts-font);display:flex;flex-direction:column;gap:1px}
.ts-song-menu__item{display:block;width:100%;text-align:left;padding:6px 10px;
    border:0;border-radius:var(--ts-radius-sm);background:transparent;color:var(--ts-text);
    font-size:var(--ts-fs-sm);cursor:pointer}
.ts-song-menu__item:hover:not(:disabled){background:var(--ts-accent-soft);color:var(--ts-accent)}
.ts-song-menu__item[aria-checked="true"]{background:var(--ts-accent-soft);color:var(--ts-accent)}
.ts-song-menu__item:focus-visible{outline:2px solid var(--ts-accent);outline-offset:-2px}
.ts-song-menu__item:disabled{color:var(--ts-faint);cursor:default}
.ts-song-menu__sep{height:1px;margin:3px 4px;background:var(--ts-border)}
`;
    document.head.appendChild(style);
}

/** Один экземпляр меню на страницу. */
let openMenu = null;
let menuDismiss = null;

function closeOpenMenu() {
    if (!openMenu) return;
    openMenu.remove();
    openMenu = null;
    document.removeEventListener("pointerdown", onDocumentPointerDown, true);
    document.removeEventListener("keydown", onDocumentKeyDown, true);
    window.removeEventListener("blur", closeOpenMenu);
    const dismiss = menuDismiss;
    menuDismiss = null;
    dismiss?.();
}

function onDocumentPointerDown(event) {
    if (openMenu && !openMenu.contains(event.target)) closeOpenMenu();
}

function onDocumentKeyDown(event) {
    if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        const focus = openMenu?.contains(document.activeElement);
        const previous = openMenu?.returnFocus;
        closeOpenMenu();
        if (focus) previous?.focus({ preventScroll: true });
    }
}

/**
 * Показать меню у курсора.
 *
 * @param {{x:number, y:number}} at точка в координатах окна.
 * @param {Array<{label:string, hint?:string, disabled?:boolean, separator?:boolean,
 *   onSelect?:() => void}>} items пункты; `separator: true` рисует черту.
 * @param {string} [scopeClass] класс темы, который надо унаследовать.
 */
export function showContextMenu(at, items, scopeClass = "ts-ui", options = {}) {
    closeOpenMenu();
    ensureMenuStyles();

    const menu = document.createElement("div");
    menu.className = `${scopeClass} ts-song-menu`;
    menu.setAttribute("role", "menu");
    if (options.label) menu.setAttribute("aria-label", options.label);
    menu.returnFocus = options.returnFocus;

    for (const item of items) {
        if (item?.separator) {
            const line = document.createElement("div");
            line.className = "ts-song-menu__sep";
            menu.appendChild(line);
            continue;
        }
        const button = document.createElement("button");
        button.type = "button";
        button.className = "ts-song-menu__item";
        button.textContent = item.label;
        if (typeof item.selected === "boolean") {
            button.setAttribute("role", "menuitemradio");
            button.setAttribute("aria-checked", String(item.selected));
        } else {
            button.setAttribute("role", "menuitem");
        }
        if (item.hint) button.title = item.hint;
        if (item.disabled) {
            button.disabled = true;
        } else {
            button.addEventListener("click", () => {
                closeOpenMenu();
                item.onSelect?.();
            });
        }
        menu.appendChild(button);
    }

    // Рисуем за пределами ноды: внутри виджета меню обрезалось бы переполнением,
    // а на холсте с зумом ещё и масштабировалось бы вместе с нодой.
    document.body.appendChild(menu);
    const unmark = markOverlayAbove(menu);

    // Положение считаем ПОСЛЕ вставки: до неё у меню нет размеров, и у нижнего
    // края экрана оно уезжало за границу.
    const rect = menu.getBoundingClientRect();
    const maxLeft = Math.max(4, window.innerWidth - rect.width - 4);
    const maxTop = Math.max(4, window.innerHeight - rect.height - 4);
    menu.style.left = `${Math.min(Math.max(4, at.x), maxLeft)}px`;
    menu.style.top = `${Math.min(Math.max(4, at.y), maxTop)}px`;

    openMenu = menu;
    menuDismiss = () => {
        unmark();
        options.onClose?.();
    };
    document.addEventListener("pointerdown", onDocumentPointerDown, true);
    document.addEventListener("keydown", onDocumentKeyDown, true);
    window.addEventListener("blur", closeOpenMenu);
    if (options.focus) {
        const buttons = Array.from(menu.querySelectorAll("button:not(:disabled)"));
        (buttons.find((button) => button.getAttribute("aria-checked") === "true") || buttons[0])
            ?.focus({ preventScroll: true });
        menu.addEventListener("keydown", (event) => {
            const index = buttons.indexOf(document.activeElement);
            const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0;
            if (!step || !buttons.length) return;
            event.preventDefault();
            event.stopPropagation();
            buttons[(index + step + buttons.length) % buttons.length]?.focus({ preventScroll: true });
        });
    }
    return () => {
        if (openMenu === menu) closeOpenMenu();
    };
}

/** Закрыть меню снаружи — например, когда нода уходит с холста. */
export function hideContextMenu() {
    closeOpenMenu();
}

/**
 * Прочитать буфер обмена. Возвращает пустую строку, если доступа нет.
 *
 * @returns {Promise<string>}
 */
export async function readClipboardText() {
    try {
        if (navigator.clipboard?.readText) return await navigator.clipboard.readText();
    } catch (error) {
        console.warn("[TS Song Creator] clipboard read refused:", error);
    }
    return "";
}

/**
 * Положить текст в буфер обмена.
 *
 * @param {string} text что копируем.
 * @returns {Promise<boolean>} удалось ли.
 */
export async function writeClipboardText(text) {
    try {
        if (navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(String(text ?? ""));
            return true;
        }
    } catch (error) {
        console.warn("[TS Song Creator] clipboard write refused:", error);
    }
    return false;
}
