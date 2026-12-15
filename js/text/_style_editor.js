import { attachTransfers } from "./_style_transfers.js";
import { api } from "/scripts/api.js";
import { TS_UI_CLASS, pickLocaleStrings } from "../_theme.js";

const messages = {
    ru: {
        mine: "Мои стили", add: "＋ Добавить", edit: "✎ Изменить", reload: "Обновить библиотеку",
        restore: "Вернуть встроенный", remove: "Удалить стиль", cancel: "Отмена", save: "Сохранить",
        imported: "Импортировано",
        legacy: "Скопируйте старый styles.json и папку img в timesaver/styles/legacy в каталоге профиля ComfyUI. Импортировать отличия от версии 4 без замены личных стилей?",
        invalid: "Проверьте custom_styles.json и права записи. Изменения заблокированы.",
        preview: "Выберите или перетащите превью", error: "Не удалось сохранить",
        labels: ["Название", "Категория", "Описание", "Промпт", "Название на русском", "Категория на русском", "Описание на русском"],
        translation: "Отдельный перевод для русского интерфейса", personal: "Изменения сохранятся в личной библиотеке для всех workflow.",
    },
    en: {
        mine: "My styles", add: "＋ Add", edit: "✎ Edit", reload: "Reload library",
        restore: "Restore built-in", remove: "Delete style", cancel: "Cancel", save: "Save",
        imported: "Imported",
        legacy: "Copy your old styles.json and img folder into timesaver/styles/legacy in your ComfyUI profile. Import changes from v4 without replacing personal styles?",
        invalid: "Check custom_styles.json and write permissions. Editing is disabled.",
        preview: "Choose or drop a preview", error: "Save failed",
        labels: ["Name", "Category", "Description", "Prompt", "Russian name", "Russian category", "Russian description"],
        translation: "Separate Russian translation", personal: "Changes apply to your personal library across workflows.",
    },
};

export function editorStrings() { return pickLocaleStrings(messages); }

export function attachEditor({ overlay, head, state, selected, reload, preview }) {
    const doc = overlay.ownerDocument;
    const t = editorStrings();
    const make = (tag, text = "") => {
        const el = doc.createElement(tag);
        el.textContent = text;
        return el;
    };
    const button = (text, fn) => {
        const el = make("button", text);
        el.type = "button";
        el.className = "ts-ui-btn";
        el.onclick = fn;
        return el;
    };
    const request = async (payload) => {
        const response = await api.fetchApi("/ts_styles/custom", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...payload, revision: state.revision }),
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || response.statusText);
        return result;
    };
    const open = (style, file) => {
        if (!state.revision || overlay.querySelector("dialog")) return;
        const dialog = make("dialog");
        dialog.className = TS_UI_CLASS + " ts-style-edit";
        const form = make("form");
        const title = make("strong", style ? t.edit : t.add);
        const info = make("small", t.personal);
        const input = make("input");
        input.type = "file";
        input.accept = "image/png,image/jpeg,image/webp,image/avif";
        input.hidden = true;
        const image = make("img");
        if (style?.preview) image.src = preview(style);
        const pick = button(t.preview, () => input.click());
        pick.prepend(image);
        const error = make("small");
        error.setAttribute("role", "alert");
        let raw;
        let pending = 0;
        const choose = async (f) => {
            if (!f) return;
            pending++;
            save.disabled = true;
            error.textContent = "";
            try {
                if (f.size > 16 * 1024 ** 2) throw new Error("Max 16 MiB");
                const reader = new FileReader();
                const data = await new Promise((resolve, reject) => {
                    reader.onload = () => resolve(reader.result);
                    reader.onerror = () => reject(reader.error);
                    reader.readAsDataURL(f);
                });
                image.src = data;
                await image.decode();
                raw = data.split(",")[1];
            } catch (e) {
                raw = null;
                error.textContent = e.message;
                image.removeAttribute("src");
            } finally { pending--; save.disabled = busy || pending > 0; }
        };
        input.onchange = () => choose(input.files[0]);
        form.ondragover = (e) => e.preventDefault();
        form.ondrop = (e) => { e.preventDefault(); e.stopPropagation(); choose(e.dataTransfer.files[0]); };
        form.append(title, info, pick, input);
        const local = make("details");
        local.append(make("summary", t.translation));
        const fields = {};
        ["name", "category", "description", "prompt", "name_ru", "category_ru", "description_ru"].forEach((key, i) => {
            const label = make("label", t.labels[i]);
            const el = make(key === "prompt" ? "textarea" : "input");
            el.name = key;
            el.value = style?.[key] || "";
            if (key === "prompt") el.value = el.value.replace(/[,\s]+$/, "");
            el.required = key === "name" || key === "prompt";
            el.maxLength = 32768;
            fields[key] = el;
            label.append(el);
            (i < 4 ? form : local).append(label);
        });
        local.open = Boolean(style?.name_ru || style?.category_ru || style?.description_ru);
        const actions = make("footer");
        const save = button(t.save, null);
        save.type = "submit";
        save.classList.add("ts-ui-btn--primary");
        let busy = false;
        const commit = async (action) => {
            if (busy || pending) return;
            busy = true;
            save.disabled = true;
            try {
                const result = await request({ action, id: style?.id, image: raw,
                    fields: Object.fromEntries(Object.entries(fields).map(([k, el]) => [k, el.value])) });
                dialog.close();
                await reload(result.selected);
            } catch (e) {
                error.textContent = t.error + " · " + e.message;
            } finally { busy = false; save.disabled = false; }
        };
        if (style?.custom) {
            const label = style.override ? t.restore : t.remove;
            actions.append(button(label, () => {
                if (confirm(label + " · " + style.name + "?")) commit("remove");
            }));
        }
        actions.append(button(t.cancel, () => dialog.close()), save);
        form.append(local, error, actions);
        form.onsubmit = (e) => { e.preventDefault(); commit("save"); };
        for (const type of ["keydown", "keyup", "pointerdown", "wheel", "click"]) {
            dialog.addEventListener(type, event => event.stopPropagation());
        }
        dialog.append(form);
        dialog.onclose = () => dialog.remove();
        overlay.append(dialog);
        dialog.showModal();
        fields.name.focus();
        if (file) choose(file);
    };
    const add = button(t.add, () => open(null));
    const edit = button(t.edit, () => open(selected()));
    const refresh = button("↻", () => reload());
    refresh.title = t.reload;
    const migrate = async () => {
        if (!confirm(t.legacy)) return;
        try {
            const result = await request({ action: "import" });
            alert(t.imported + " · " + result.count);
            await reload();
        } catch (e) { alert(t.error + " · " + e.message); }
    };
    head.append(add, edit, refresh, ...attachTransfers({ overlay, state, selected, reload, make, button, migrate }));
    if (!state.revision) {
        add.disabled = true;
        head.append(make("small", t.invalid));
    }
    return {
        sync() { edit.disabled = !state.revision || !selected(); },
        bind(card, style) {
            card.ondragover = (e) => e.preventDefault();
            card.ondrop = (e) => {
                e.stopPropagation();
                e.preventDefault();
                const file = e.dataTransfer.files[0];
                if (file) open(style, file);
            };
        },
    };
}
