import { api } from "/scripts/api.js";
import { TS_UI_CLASS, pickLocaleStrings } from "../_theme.js";

const labels = {
    ru: {
        export: "Экспорт", import: "Импорт", one: "Выбранный стиль", all: "Все мои стили",
        choose: "Выбрать ZIP", drop: "Перетащите ZIP сюда или в окно библиотеки", old: "Из старой папки legacy",
        conflicts: "Совпадений по ID", total: "Стилей в архиве", skip: "Пропустить совпадения",
        replace: "Заменить в личной библиотеке", copy: "Сохранить оба", go: "Импортировать",
        done: "Импортировано", skipped: "Пропущено", cancel: "Отмена", wait: "Проверка…",
    },
    en: {
        export: "Export", import: "Import", one: "Selected style", all: "All my styles",
        choose: "Choose ZIP", drop: "Drop a ZIP here or in the library", old: "From legacy folder",
        conflicts: "Matching IDs", total: "Styles in archive", skip: "Skip matches",
        replace: "Replace in personal library", copy: "Keep both", go: "Import",
        done: "Imported", skipped: "Skipped", cancel: "Cancel", wait: "Checking…",
    },
};

export function attachTransfers({ overlay, state, selected, reload, make, button, migrate }) {
    const t = pickLocaleStrings(labels);
    const doc = overlay.ownerDocument;
    const send = async (mode, file, id) => {
        const query = new URLSearchParams({ mode, revision: state.revision });
        if (id) query.set("id", id);
        const response = await api.fetchApi("/ts_styles/zip?" + query, {
            method: "POST", headers: { "Content-Type": "application/zip" }, body: file,
        });
        if (!response.ok) throw new Error((await response.json()).error || response.statusText);
        return mode === "export" ? response.blob() : response.json();
    };
    const open = (exporting, dropped) => {
        if (!state.revision || overlay.querySelector("dialog")) return;
        const dialog = make("dialog");
        dialog.className = TS_UI_CLASS + " ts-style-edit";
        const box = make("form");
        box.onsubmit = e => e.preventDefault();
        const title = make("strong", (exporting ? t.export : t.import) + " ZIP");
        const status = make("small");
        status.setAttribute("role", "status");
        const cancel = button(t.cancel, () => dialog.close());
        box.append(title, status);
        dialog.append(box);
        dialog.onclose = () => dialog.remove();
        overlay.append(dialog);
        dialog.showModal();
        let busy = false;
        dialog.oncancel = e => { if (busy) e.preventDefault(); };
        const run = async fn => {
            if (busy) return;
            busy = true;
            box.inert = true;
            status.textContent = t.wait;
            try { await fn(); }
            catch (e) { status.textContent = e.message; }
            finally { busy = false; box.inert = false; }
        };
        if (exporting) {
            const download = (id) => run(async () => {
                const blob = await send("export", undefined, id);
                const link = make("a");
                link.href = URL.createObjectURL(blob);
                link.download = id ? "TS-" + id.replace(/[^a-z0-9_-]/gi, "_").slice(0, 80) + ".zip" : "TS-my-styles.zip";
                link.click();
                setTimeout(() => URL.revokeObjectURL(link.href), 30000);
                dialog.close();
            });
            const style = selected();
            const count = state.styles.filter(s => s.custom).length;
            const one = button(t.one + (style ? " · " + style.name : ""), () => download(style.id));
            one.disabled = !style?.id;
            const all = button(t.all + " · " + count, () => download());
            all.disabled = !count;
            box.append(one, all, cancel);
            return;
        }
        const fileInput = make("input");
        fileInput.type = "file";
        fileInput.accept = ".zip,application/zip";
        fileInput.hidden = true;
        const inspect = file => run(async () => {
            if (!file || file.size > 128 * 1024 ** 2) throw new Error("ZIP · max 128 MiB");
            const { total, conflicts } = await send("inspect", file);
            const mode = make("select");
            mode.className = "ts-ui-select";
            for (const key of ["skip", "copy", "replace"]) {
                const opt = make("option", t[key]);
                opt.value = key;
                mode.append(opt);
            }
            status.textContent = t.total + " · " + total + "  /  " + t.conflicts + " · " + conflicts.length;
            box.replaceChildren(title, make("small", file.name), status);
            if (conflicts.length) {
                const list = make("small", conflicts.slice(0, 8).join(", ") + (conflicts.length > 8 ? " …" : ""));
                list.style.overflowWrap = "anywhere";
                box.append(list, mode);
            }
            const apply = button(t.go, () => run(async () => {
                const result = await send(mode.value, file);
                dialog.close();
                await reload();
                alert(t.done + " · " + result.count + " / " + t.skipped + " · " + result.skipped);
            }));
            apply.classList.add("ts-ui-btn--primary");
            box.append(apply, cancel);
        });
        fileInput.onchange = () => {
            const file = fileInput.files[0];
            fileInput.value = "";
            if (file) inspect(file);
        };
        dialog.ondragover = e => e.preventDefault();
        dialog.ondrop = e => { e.preventDefault(); e.stopPropagation(); inspect(e.dataTransfer.files[0]); };
        const legacy = button(t.old, () => { dialog.close(); migrate(); });
        box.append(make("small", t.drop), fileInput, button(t.choose, () => fileInput.click()), legacy, cancel);
        if (dropped) inspect(dropped);
    };
    overlay.addEventListener("dragover", e => e.preventDefault());
    overlay.addEventListener("drop", e => {
        if (overlay.querySelector("dialog")) return;
        const file = e.dataTransfer.files[0];
        if (!file?.name.toLowerCase().endsWith(".zip")) return;
        e.preventDefault();
        e.stopPropagation();
        open(false, file);
    }, true);
    const upload = button(t.import, () => open(false));
    const download = button(t.export, () => open(true));
    upload.disabled = download.disabled = !state.revision;
    return [upload, download];
}
