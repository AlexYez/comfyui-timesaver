// Keep stress as a combining acute (U+0301) after the selected vowel.
export const STRESS_MARK = "\u0301";

/**
 * Гласные, доступные в ручном редакторе.
 *
 * ⚠️ `ё` здесь тоже есть, хотя она и так всегда ударная: человек вправе
 * поставить знак явно, а модель — прочитать его. Запрещать это не за что.
 */
const VOWELS = "аеёиоуыэюяіїєАЕЁИОУЫЭЮЯІЇЄaeiouyAEIOUY";

/**
 * Гласная ли это (без учёта уже стоящего ударения).
 *
 * @param {string} char один символ.
 * @returns {boolean}
 */
function isVowel(char) {
    return typeof char === "string" && char.length === 1 && VOWELS.includes(char);
}

/** Find one word and offer a separate spelling for each vowel. */
export function wordStressChoices(text, start, end = start) {
    const words = /\[[^\]\r\n]*\]|[\p{L}][\p{L}\p{M}]*(?:[-‑'’][\p{L}][\p{L}\p{M}]*)*/gu;
    const selected = start < end;
    let target = null;
    for (const match of text.matchAll(words)) {
        const index = match.index;
        const boundary = index + match[0].length;
        if (selected) {
            if (index >= end) break;
            if (boundary <= start) continue;
            if (target) return null;
        } else {
            if (index > start) break;
            if (boundary < start) continue;
        }
        target = match;
        if (!selected && start < boundary) break;
    }

    if (!target || target[0].startsWith("[")) return null;
    const { 0: word, index } = target;
    // Browser word selection can include nearby spaces or punctuation.
    const boundary = index + word.length;
    if (selected && /[^\s\p{P}]/u.test(text.slice(start, index) + text.slice(boundary, end))) return null;

    const plain = stripAllStress(word);
    const variants = [];
    for (let i = 0; i < plain.length; i += 1) {
        if (!isVowel(plain[i])) continue;
        // Keep any other combining marks attached to the vowel.
        let after = i + 1;
        while (/\p{M}/u.test(plain[after] ?? "")) after += 1;
        variants.push(plain.slice(0, after) + STRESS_MARK + plain.slice(after));
    }
    return variants.length ? { start: index, end: boundary, word, plain, variants } : null;
}

/**
 * Снять все ударения в тексте — для случая «вставил из словаря, не надо».
 *
 * @param {string} text содержимое поля.
 * @returns {string} текст без комбинирующих акутов.
 */
export function stripAllStress(text) {
    return String(text ?? "").split(STRESS_MARK).join("");
}

/**
 * Сколько ударений уже стоит — для строки состояния.
 *
 * @param {string} text содержимое поля.
 * @returns {number}
 */
export function countStress(text) {
    return String(text ?? "").split(STRESS_MARK).length - 1;
}
