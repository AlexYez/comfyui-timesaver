// Edit the original widgets so wired inputs, filename tokens and
// positional workflow serialization still use the same values.
export function addAudioExportSettings(node, topbar, L) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "ts-ui-btn ts-ui-btn--icon ts-audio-saver__settings-button";
    button.setAttribute("aria-label", L.exportSettings);
    button.title = L.exportSettings;
    button.textContent = "⚙︎";
    const panel = document.createElement("div");
    panel.className = "ts-audio-loader__palette ts-audio-saver__settings";
    panel.popover = "auto";
    button.popoverTargetElement = panel;
    const controls = [];
    const refresh = () => {
        const format = controls.find(({ widget }) => widget.name === "format");
        for (const { widget, control, label } of controls) {
            if (control.type === "checkbox") control.checked = widget.value === true;
            else control.value = widget.value;
            control.disabled = node.inputs?.some(input => input.name === widget.name && input.link != null) ?? false;
            label.hidden = widget.name === "mp3_bitrate" && format
                && format.widget.value !== "MP3" && !format.control.disabled;
        }
    };
    for (const [name, title] of [
        ["format", L.fileFormat],
        ["mp3_bitrate", L.mp3Bitrate],
        ["save_workflow_png", L.saveWorkflowPng],
    ]) {
        const widget = node.widgets?.find(item => item.name === name);
        if (!widget) continue;
        widget.hidden = true;
        const label = document.createElement("label");
        const checkbox = name === "save_workflow_png";
        const control = document.createElement(checkbox ? "input" : "select");
        if (checkbox) {
            control.type = "checkbox";
            label.title = L.saveWorkflowPngTip;
        } else {
            for (const value of widget.options.values) control.add(new Option(value, value));
        }
        control.addEventListener("change", () => {
            const value = checkbox ? control.checked : control.value;
            widget.value = value;
            widget.callback?.(value);
            node.graph?.change?.();
            refresh();
        });
        label.append(title, control);
        panel.append(label);
        controls.push({ widget, control, label });
    }
    panel.addEventListener("beforetoggle", event => {
        if (event.newState === "open") refresh();
    });
    panel.addEventListener("toggle", event => {
        if (event.newState !== "open") return;
        const rect = button.getBoundingClientRect();
        const { width, height } = panel.getBoundingClientRect();
        panel.style.left = Math.max(4, Math.min(rect.left, window.innerWidth - width - 4)) + "px";
        panel.style.top = (rect.bottom + height + 8 < window.innerHeight
            ? rect.bottom + 4 : Math.max(4, rect.top - height - 4)) + "px";
    });
    topbar.append(button, panel);
}
