import { TS_UI_CLASS, pickLocaleStrings } from "../../_theme.js";
import { showContextMenu } from "./_song_menu.js";
import { wordStressChoices } from "./_song_stress.js";
import { textOffsetAtPoint } from "./_song_text_hit.js";

const STRINGS = {
    en: {
        label: "Word stress",
        tooltip: "Double-click a word, place the caret in it, or hover over it. Then click here or press Alt+A.",
        noWord: "Select one word, place the caret inside it, or point at it.",
        remove: "Without stress",
    },
    ru: {
        label: "Ударение в слове",
        tooltip: "Выделите слово двойным кликом, поставьте в него курсор или наведите на него. Затем нажмите эту кнопку или Alt+A.",
        noWord: "Выделите одно слово, поставьте в него курсор или наведите на него.",
        remove: "Без ударения",
    },
};

export function attachWordStressEditor(editor, className) {
    const doc = editor.ownerDocument;
    const labels = pickLocaleStrings(STRINGS);
    const button = doc.createElement("button");
    button.type = "button";
    button.className = className;
    button.textContent = "А́";
    button.title = labels.tooltip;
    button.setAttribute("aria-label", labels.label);
    button.setAttribute("aria-haspopup", "menu");
    button.setAttribute("aria-expanded", "false");

    const listeners = new AbortController();
    const options = { signal: listeners.signal };
    let hoverPoint = null;
    let wordAtPress = null;
    let closeMenu = null;

    const clearHover = () => { hoverPoint = null; };
    editor.addEventListener("input", clearHover, options);
    editor.addEventListener("pointerdown", clearHover, options);
    editor.addEventListener("scroll", clearHover, options);
    editor.addEventListener("pointermove", (event) => {
        if (event.pointerType === "mouse" || event.pointerType === "pen") {
            hoverPoint = { x: event.clientX, y: event.clientY };
        }
    }, options);

    function currentWord(point) {
        const { selectionStart: start, selectionEnd: end, value } = editor;
        if (start !== end) return wordStressChoices(value, start, end);
        const offset = textOffsetAtPoint(editor, point);
        return (offset === null ? null : wordStressChoices(value, offset))
            ?? wordStressChoices(value, start);
    }

    function applyWordStress(word, spelling) {
        if (!editor.isConnected || editor.disabled || editor.readOnly) return;
        if (editor.value.slice(word.start, word.end) !== word.word) return;
        editor.focus({ preventScroll: true });
        editor.setSelectionRange(word.start, word.end);
        if (spelling === word.word) return;
        // insertText preserves Chromium's undo history and emits a normal input event.
        if (!doc.execCommand?.("insertText", false, spelling)) {
            editor.setRangeText(spelling, word.start, word.end, "select");
            editor.dispatchEvent(new Event("input", { bubbles: true }));
        }
        editor.setSelectionRange(word.start, word.start + spelling.length);
    }

    function openMenu(at, word, returnFocus = editor) {
        const choices = word?.variants.map((variant) => ({
            label: variant,
            selected: variant === word.word,
            onSelect: () => applyWordStress(word, variant),
        })) || [{ label: labels.noWord, disabled: true }];
        if (word && word.word !== word.plain) {
            choices.push({ separator: true }, {
                label: labels.remove,
                onSelect: () => applyWordStress(word, word.plain),
            });
        }
        if (word) {
            editor.focus({ preventScroll: true });
            editor.setSelectionRange(word.start, word.end);
        }
        closeMenu = showContextMenu(at, choices, TS_UI_CLASS, {
            label: labels.label, focus: true, returnFocus,
            onClose: () => {
                closeMenu = null;
                button.setAttribute("aria-expanded", "false");
            },
        });
        button.setAttribute("aria-expanded", "true");
    }

    function buttonPosition() {
        const { left, bottom } = button.getBoundingClientRect();
        return { x: left, y: bottom + 4 };
    }

    function reset() {
        closeMenu?.();
        clearHover();
        wordAtPress = null;
    }

    button.addEventListener("pointerdown", (event) => {
        wordAtPress = currentWord(hoverPoint);
        event.preventDefault();
    }, options);
    button.addEventListener("click", (event) => {
        const word = event.detail ? wordAtPress ?? currentWord(hoverPoint) : currentWord(null);
        wordAtPress = null;
        openMenu(buttonPosition(), word, button);
    }, options);
    editor.addEventListener("keydown", (event) => {
        if (event.altKey && !event.ctrlKey && !event.metaKey && event.code === "KeyA") {
            event.preventDefault();
            event.stopPropagation();
            openMenu(buttonPosition(), currentWord(hoverPoint));
        } else if (!event.altKey) {
            clearHover();
        }
    }, options);

    return {
        button,
        label: labels.label,
        openAt: (point) => openMenu(point, currentWord(point)),
        reset,
        dispose() {
            reset();
            listeners.abort();
        },
    };
}
