// Shared setup for TS_AudioLoader and TS_AudioPreview. Public exports at the
// bottom; the registerExtension calls live in the per-node entry points
// (./ts-audio-loader.js, ./ts-audio-preview.js) so each node owns its own
// stable extension ID.

import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

import { TS_UI_CLASS, ensureThemeStyles, getThemeColors, getUiLanguage, pickLocaleStrings } from "../../_theme.js";
import { hideWidget as sharedHideWidget } from "../../_dom_widget.js";
import { guardPlayback } from "../../_media/_playback_guard.js";
import { drawPeakBars } from "../../_media/_wave.js";
import { watchWiredSource } from "../../_wired_source.js";
import { openFullscreenOverlay } from "../../_fullscreen.js";
import { icon } from "../../_media/_icons.js";
import { addAudioExportSettings } from "./_audio_export_settings.js";

export const LOADER_NODE_NAME = "TS_AudioLoader";
export const SAVER_NODE_NAME = "TS_AudioSaver";
export const PREVIEW_NODE_NAME = "TS_AudioPreview";
const ROUTE_BASE = "/ts_audio_loader";
const STYLE_ID = "ts-audio-loader-styles";
export const DOM_WIDGET_NAME = "ts_audio_loader";
export const PREVIEW_UI_KEY = "ts_audio_preview";
const INPUT_MODE = "mode";
const INPUT_SOURCE_PATH = "source_path";
const INPUT_CROP_START = "crop_start_seconds";
const INPUT_CROP_END = "crop_end_seconds";
const INPUT_PREVIEW_STATE = "preview_state_json";
const DEFAULT_NODE_SIZE = [560, 400];
const MIN_NODE_WIDTH = 440;
// Per-node minimum height so the pane's controls (…Play) never clip on first
// load: the preview's chrome is just title + audio slot (~44px) over ~245px of
// content; the loader adds the source_path combo (~92px) over ~310px. A shared
// minimum would either clip the loader or make the preview needlessly tall.
const MIN_NODE_HEIGHT_PREVIEW = 320;
const MIN_NODE_HEIGHT_LOADER = 420;
const MIN_NODE_HEIGHT_SAVER = 174;
const MIN_PANE_HEIGHT_SAVER = 104;
// Chrome allowance, used ONLY to turn the per-node minimum node height into the
// pane's minimum (getMinHeight). It is deliberately NOT used for the ceiling:
// a single estimate cannot fit both nodes (the renderer's real chrome is ~110
// on the loader and ~46 on the preview), and subtracting it from node.height
// capped the preview's pane 60px short — its transport row was clipped while
// empty node showed underneath. The ceiling is a constant instead, so the pane
// simply fills whatever slot the node's own layout leaves.
const HEADER_FOOTER_HEIGHT = 118;
// Ceiling for the pane — a plain "no practical limit", same as js/_dom_widget.js.
const MAX_PANE_HEIGHT = 8192;
const HANDLE_HITBOX = 10;
const MIN_ZOOM = 1;
const MAX_ZOOM = 200;
const ZOOM_STEP = 1.5;
const WHEEL_ZOOM_STEP = 1.2;
const SCROLL_THUMB_MIN_PX = 32;
const PROP_ZOOM = "ts_audio_loader_zoom";
const PROP_VIEW_START = "ts_audio_loader_view_start";
const MEDIA_UPLOAD_ACCEPT = [
    ".aac", ".aif", ".aiff", ".avi", ".flac", ".flv", ".m2ts", ".m4a", ".m4v", ".mkv", ".mov",
    ".mp3", ".mp4", ".mpeg", ".mpg", ".mts", ".ogg", ".opus", ".ts", ".wav", ".webm", ".wma",
    "audio/*", "video/*",
].join(",");

// User-visible strings. Resolved per setup call via pickLocaleStrings so the
// active ComfyUI locale is honoured; console.* messages stay English.
const STRINGS = {
    en: {
        statusPreviewIdle: "Connect audio and queue once to preview.",
        statusChooseFile: "Choose file to upload or record from microphone.",
        loadAudio: "Load Audio",
        startRecord: "Start Record",
        stopRecord: "Stop Record",
        resetCrop: "Reset Crop",
        waveformColor: "Waveform colour",
        exportSettings: "Export settings",
        fileFormat: "Format",
        mp3Bitrate: "MP3 bitrate (kbps)",
        saveWorkflowPng: "Save workflow PNG",
        saveWorkflowPngTip: "Save a waveform image beside each track. Drag the PNG into ComfyUI to reopen the workflow.",
        customColor: "Custom colour",
        fullscreen: "Full screen",
        closeFullscreen: "Close (Esc)",
        zoomOutTitle: "Zoom out (Ctrl/Cmd + wheel down)",
        zoomInTitle: "Zoom in (Ctrl/Cmd + wheel up)",
        fit: "Fit",
        fitTitle: "Reset zoom and pan to full waveform",
        noFile: "No file selected",
        loopTitle: "Loop playback",
        toLoopStartTitle: "Send the playhead back to the start of the loop",
        loadAudioTitle: "Pick an audio or video file — it is uploaded into the ComfyUI input folder",
        startRecordTitle: "Record from the microphone straight into this node",
        resetCropTitle: "Take the whole file again, dropping the trim",
        playTitle: "Play or pause the selected range (Space)",
        cropFull: "Crop: full",
        cropRange: (from, to, length) => `Crop: ${from} -> ${to} | Length: ${length}`,
        loadingWaveform: "Loading waveform...",
        statsAudio: "audio",
        statsVideoAudio: "video audio",
        statsHz: (value) => `${value} Hz`,
        statsCh: (value) => `${value} ch`,
        dragHint: "Drag on waveform to crop. Double-click resets full range.",
        mediaLoaded: "Media loaded.",
        incomingAudio: "Incoming audio",
        metadataFailed: "Failed to load media metadata.",
        mediaFailed: "Failed to load media.",
        uploadingMedia: "Uploading media...",
        uploadFailed: "Upload failed.",
        uploadMediaFailed: "Failed to upload media.",
        processingRecording: "Processing recording...",
        micRecordingName: "Microphone Recording.wav",
        recordingSaved: "Recording saved. Loading waveform...",
        recordingUploadFailed: "Failed to upload recording.",
        recording: "Recording from microphone...",
        micDenied: "Microphone access denied.",
        recordingSaveFailed: "Failed to save recording.",
        autoplayBlocked: "Browser blocked autoplay. Press play again.",
        codecUnavailable: "Browser preview is unavailable for this codec, but ffmpeg loading still works.",
        wiredName: (file) => (file ? `wire: ${file}` : "file from the wire"),
        wiredStatus: "Files come from the wire (path) — each loads whole, the crop is not applied.",
    },
    ru: {
        statusPreviewIdle: "Подключите аудио и запустите очередь один раз для предпросмотра.",
        statusChooseFile: "Выберите файл или запишите с микрофона.",
        loadAudio: "Загрузить аудио",
        startRecord: "Записать",
        stopRecord: "Остановить запись",
        resetCrop: "Сбросить обрезку",
        waveformColor: "Цвет звуковой волны",
        exportSettings: "Настройки экспорта",
        fileFormat: "Формат",
        mp3Bitrate: "Битрейт MP3 (кбит/с)",
        saveWorkflowPng: "Сохранять workflow в PNG",
        saveWorkflowPngTip: "Сохраняет картинку звуковой волны рядом с дорожкой. Перетащите PNG в ComfyUI, чтобы открыть workflow.",
        customColor: "Свой цвет",
        fullscreen: "На весь экран",
        closeFullscreen: "Закрыть (Esc)",
        zoomOutTitle: "Отдалить (Ctrl/Cmd + колесо вниз)",
        zoomInTitle: "Приблизить (Ctrl/Cmd + колесо вверх)",
        fit: "Вписать",
        fitTitle: "Сбросить масштаб и показать всю волну",
        noFile: "Файл не выбран",
        loopTitle: "Зациклить воспроизведение",
        toLoopStartTitle: "Вернуть курсор в начало лупа",
        loadAudioTitle: "Выбрать аудио- или видеофайл — он загрузится в папку input ComfyUI",
        startRecordTitle: "Записать с микрофона прямо в эту ноду",
        resetCropTitle: "Взять файл целиком, сбросив обрезку",
        playTitle: "Воспроизвести или остановить выделенный кусок (пробел)",
        cropFull: "Обрезка: весь файл",
        cropRange: (from, to, length) => `Обрезка: ${from} -> ${to} | Длина: ${length}`,
        loadingWaveform: "Загрузка волны...",
        statsAudio: "аудио",
        statsVideoAudio: "аудио из видео",
        statsHz: (value) => `${value} Гц`,
        statsCh: (value) => `${value} кан.`,
        dragHint: "Тяните по волне, чтобы обрезать. Двойной клик — весь диапазон.",
        mediaLoaded: "Медиа загружено.",
        incomingAudio: "Входящее аудио",
        metadataFailed: "Не удалось загрузить метаданные медиа.",
        mediaFailed: "Не удалось загрузить медиа.",
        uploadingMedia: "Загрузка медиа...",
        uploadFailed: "Ошибка загрузки.",
        uploadMediaFailed: "Не удалось загрузить медиа.",
        processingRecording: "Обработка записи...",
        micRecordingName: "Запись с микрофона.wav",
        recordingSaved: "Запись сохранена. Загрузка волны...",
        recordingUploadFailed: "Не удалось загрузить запись.",
        recording: "Идёт запись с микрофона...",
        micDenied: "Нет доступа к микрофону.",
        recordingSaveFailed: "Не удалось сохранить запись.",
        autoplayBlocked: "Браузер заблокировал автовоспроизведение. Нажмите play ещё раз.",
        codecUnavailable: "Браузер не может воспроизвести этот кодек, но загрузка через ffmpeg работает.",
        wiredName: (file) => (file ? `провод: ${file}` : "файл по проводу"),
        wiredStatus: "Файлы приходят по проводу (path) — каждый берётся целиком, обрезка не применяется.",
    },
};
function makeCursor(svg, fallback = "ew-resize") {
    return `url("data:image/svg+xml;utf8,${encodeURIComponent(svg)}") 12 12, ${fallback}`;
}
// Crop-handle cursors are baked into data: URIs at module load, so they cannot
// read --ts-* tokens or getThemeColors (no document yet). They are also drawn
// OVER the waveform, which is the deliberate "over media" exception: an
// achromatic light grey / white pair reads on any waveform colour, the same way
// the LaMa brush ring stays white rather than taking the accent.
const HANDLE_CURSOR = makeCursor(
    `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">
        <rect x="4" y="4" width="2" height="16" rx="1" fill="#d8d8dc"/>
        <rect x="18" y="4" width="2" height="16" rx="1" fill="#d8d8dc"/>
        <path d="M9 12h6" stroke="#d8d8dc" stroke-width="1.8" stroke-linecap="round"/>
    </svg>`,
);
const HANDLE_ACTIVE_CURSOR = makeCursor(
    `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">
        <rect x="4" y="3" width="2" height="18" rx="1" fill="#ffffff"/>
        <rect x="18" y="3" width="2" height="18" rx="1" fill="#ffffff"/>
        <path d="M9 12h6" stroke="#ffffff" stroke-width="2" stroke-linecap="round"/>
    </svg>`,
);
const DEFAULT_WAVE_CURSOR = "crosshair";

function ensureStyles() {
    // Colours come from the shared --ts-* tokens in js/_theme.js; this
    // stylesheet is layout only. Never hard-code a colour below.
    ensureThemeStyles();
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
.ts-audio-loader{width:100%;height:100%;min-height:0;box-sizing:border-box;padding:8px;display:flex;flex-direction:column;gap:8px;color:var(--ts-text);font-family:var(--ts-font);background:var(--ts-bg);border:1px solid var(--ts-border-soft);border-radius:12px;overflow:hidden;container-type:inline-size}
/* ⚠️ nowrap ОБЯЗАТЕЛЕН во всех рядах, лежащих В ПОТОКЕ панели. Потолок высоты
   виджета читает высоту самой ноды (getMaxHeight ниже), и это безопасно ровно
   до тех пор, пока min-content панели не растёт. Ряд с flex-wrap:wrap при
   сужении переносил кнопки на вторую строку, min-content увеличивался, Vue
   растил ноду под содержимое, потолок читал новую высоту — и нода уезжала
   вниз, пока её пытались сузить. На узкой панели меняем подписи на значки
   и оставляем кнопки и масштаб в одном ряду. */
.ts-audio-loader__topbar{display:flex;align-items:center;justify-content:flex-end;gap:8px;flex:none;min-width:0}
.ts-audio-loader__actions{display:flex;align-items:center;gap:6px;flex:none}
.ts-audio-loader__source-actions{margin-inline-end:auto}
.ts-audio-loader__actions .ts-audio-loader__button{display:inline-flex;align-items:center;justify-content:center;box-sizing:border-box;min-height:28px;white-space:nowrap}
.ts-audio-loader__action-icon{display:none;line-height:0}
.ts-audio-loader__action-icon svg{fill:none}
.ts-audio-loader__action-icon .ts-ico-solid{fill:currentColor}
.ts-audio-loader__swatch{appearance:none;box-sizing:border-box;width:22px;height:22px;min-width:22px;padding:0;flex:none;border:1px solid var(--ts-border-strong);border-radius:50%;background:var(--swatch);cursor:pointer}
.ts-audio-loader__swatch[aria-pressed=true]{outline:2px solid var(--ts-text);outline-offset:1px}
.ts-audio-loader__palette{position:fixed;inset:auto;margin:0;padding:10px;border:1px solid var(--ts-border);border-radius:10px;background:var(--ts-surface);color:var(--ts-text)}
.ts-audio-loader__palette:popover-open{display:grid;grid-template-columns:repeat(4,22px);gap:8px}
.ts-audio-saver__settings:popover-open{grid-template-columns:1fr;min-width:180px}
.ts-audio-saver__settings-button{font-size:16px;line-height:1}
.ts-audio-saver__settings label:not([hidden]){display:flex;align-items:center;justify-content:space-between;gap:12px}
.ts-audio-saver__settings select{color:var(--ts-text);background:var(--ts-surface);border:1px solid var(--ts-border);border-radius:4px;padding:2px 4px}
.ts-audio-saver__settings input[type=checkbox]{accent-color:var(--ts-accent);margin:0}
.ts-audio-loader__custom{grid-column:1/-1;position:relative;text-align:center;cursor:pointer}
.ts-audio-loader__custom input{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:pointer}
.ts-audio-loader__custom:focus-within{outline:2px solid var(--ts-text)}
.ts-audio-loader__fullscreen{flex:0 0 auto}
.ts-audio-loader--fullscreen{flex:1;min-height:0;height:100%}
.ts-audio-loader__button{border:1px solid var(--ts-border);background:var(--ts-surface);color:var(--ts-text);border-radius:8px;padding:6px 12px;font-size:var(--ts-fs-sm);cursor:pointer}
.ts-audio-loader__button:hover{background:var(--ts-surface-hover);border-color:var(--ts-border-strong)}
.ts-audio-loader__button.is-primary{background:var(--ts-accent);border-color:var(--ts-accent-strong);color:var(--ts-accent-contrast);font-weight:700}
.ts-audio-loader__button.is-danger{background:var(--ts-danger);border-color:var(--ts-danger);color:var(--ts-bg)}
.ts-audio-loader__meta{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:4px 8px;align-items:center}
.ts-audio-loader__file{min-width:0;font-size:var(--ts-fs);font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ts-audio-loader__status,.ts-audio-loader__stats,.ts-audio-loader__timeline,.ts-audio-loader__crop{font-size:var(--ts-fs-sm);color:var(--ts-muted)}
.ts-audio-loader__status{grid-column:1/-1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ts-audio-loader__stats{display:inline-flex;gap:10px;flex-wrap:nowrap;justify-content:flex-end;min-width:0;overflow:hidden;white-space:nowrap}
.ts-audio-loader__wave-wrap{position:relative;flex:1 1 auto;min-height:0;border-radius:12px;overflow:hidden;border:1px solid var(--ts-border-soft);background:repeating-linear-gradient(90deg,var(--ts-border-soft) 0 1px,transparent 1px 80px),var(--ts-sunken)}
/* Absolute, NOT in-flow: the <canvas> carries an intrinsic pixel height (set
   from its rendered size in drawWaveform). In flow that height became the
   wave-wrap's min-content, which the Nodes 2.0 (Vue) layout grew the node to
   fit — feeding the next draw a taller canvas and stretching the node down on
   every tab switch. Positioned absolute it fills the pane but contributes no
   min-content, so only the pane's own min-height bounds the node. */
.ts-audio-loader__canvas{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:crosshair}
.ts-audio-loader__empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;text-align:center;padding:16px;color:var(--ts-muted);font-size:var(--ts-fs);pointer-events:none}
.ts-audio-loader__bottom{display:grid;grid-template-columns:auto minmax(0,1fr);gap:8px;align-items:center;flex:none}
.ts-audio-loader__transport{display:flex;align-items:center;gap:6px;white-space:nowrap}
.ts-audio-loader__play{box-sizing:border-box;flex:none;width:34px;height:34px;padding:0;border-radius:999px;border:1px solid var(--ts-border);background:var(--ts-surface);color:var(--ts-text);cursor:pointer;display:inline-flex;align-items:center;justify-content:center}
.ts-audio-loader__timeline,.ts-audio-loader__crop{font-variant-numeric:tabular-nums}
.ts-audio-loader__crop{min-width:0;justify-self:end;max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ts-audio-loader__crop-compact{display:none}
.ts-audio-loader__play:hover{background:var(--ts-surface-hover);border-color:var(--ts-border-strong)}
.ts-audio-loader__play.is-active{background:var(--ts-accent);border-color:var(--ts-accent-strong);color:var(--ts-accent-contrast)}
.ts-audio-loader__play svg{width:14px;height:14px;fill:currentColor;pointer-events:none}
.ts-audio-loader__play svg *{pointer-events:none}
.ts-audio-loader__hidden-media{position:absolute;width:1px;height:1px;opacity:0;pointer-events:none}
/* File inputs are parked off-screen instead of collapsed to 1x1: some browsers
   refuse a programmatic .click() on a collapsed input (CLAUDE.md 12.5.11). */
.ts-audio-loader__hidden-input{position:fixed;left:-9999px;top:-9999px;opacity:0;pointer-events:none}
.ts-audio-loader__zoom-group{display:inline-flex;align-items:stretch;flex:none;min-height:26px;border:1px solid var(--ts-border);border-radius:8px;overflow:hidden;background:var(--ts-surface)}
.ts-audio-loader__zoom-btn{flex:none;border:none;background:transparent;color:var(--ts-text);padding:6px 8px;font-size:var(--ts-fs);line-height:1;cursor:pointer;border-radius:0;min-width:30px;white-space:nowrap}
.ts-audio-loader__zoom-btn+.ts-audio-loader__zoom-btn{border-left:1px solid var(--ts-border)}
.ts-audio-loader__zoom-btn:hover{background:var(--ts-surface-hover)}
.ts-audio-loader__zoom-btn:focus-visible{outline:2px solid var(--ts-accent);outline-offset:-2px}
.ts-audio-loader__zoom-btn:disabled{opacity:.35;cursor:not-allowed}
.ts-audio-loader__zoom-label{display:inline-flex;align-items:center;justify-content:center;box-sizing:border-box;min-width:42px;padding:0 6px;font-size:var(--ts-fs-sm);font-variant-numeric:tabular-nums;color:var(--ts-muted);white-space:nowrap}
.ts-audio-loader__scrollbar{display:none;height:14px;flex:0 0 14px;background:var(--ts-sunken);border:1px solid var(--ts-border-soft);border-radius:6px;overflow:hidden;position:relative;user-select:none;touch-action:none}
.ts-audio-loader__scrollbar.is-active{display:block}
.ts-audio-loader__scrollbar-thumb{position:absolute;top:0;bottom:0;background:var(--ts-border-soft);border:1px solid var(--ts-border);border-radius:5px;min-width:32px;cursor:grab;box-sizing:border-box}
.ts-audio-loader__scrollbar-thumb:active{cursor:grabbing;background:var(--ts-border)}
.ts-audio-saver:not(.ts-audio-loader--fullscreen){
    display:grid;grid-template-columns:auto minmax(0,1fr) auto;grid-template-rows:minmax(26px,1fr) auto auto;
    align-items:center;gap:2px 6px;padding:4px 6px;
    & .ts-audio-loader__wave-wrap{grid-area:1/1/2/-1;align-self:stretch;min-height:0;border-radius:6px}
    & .ts-audio-loader__scrollbar{grid-area:2/1/3/-1;height:10px}
    & .ts-audio-loader__bottom{grid-area:3/1;display:block}
    & .ts-audio-loader__play{width:26px;height:26px}
    & .ts-audio-loader__meta{grid-area:3/2;display:block;min-width:0}
    & .ts-audio-loader__status,& .ts-audio-loader__stats,& .ts-audio-loader__actions,& .ts-audio-loader__crop{display:none}
    & .ts-audio-loader__meta[data-alert] .ts-audio-loader__file{display:none}
    & .ts-audio-loader__meta[data-alert] .ts-audio-loader__status{display:block;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
    & .ts-audio-loader__topbar{grid-area:3/3;gap:6px}
    & .ts-audio-loader__empty{padding:4px}
}
@container (max-width:600px){
    .ts-audio-loader__actions .ts-audio-loader__button{width:30px;padding:0}
    .ts-audio-loader__action-icon{display:inline-block}
    .ts-audio-loader__action-label,.ts-audio-loader__crop-full{display:none}
    .ts-audio-loader__crop-compact{display:inline}
}
@container (max-width:340px){
    .ts-audio-loader__topbar,.ts-audio-loader__actions{gap:4px}
    .ts-audio-loader__transport{gap:4px}
    .ts-audio-loader__play{width:28px;height:28px}
}`;
    document.head.appendChild(style);
}

function stopPropagation(element, events) { events.forEach((name) => element.addEventListener(name, (event) => event.stopPropagation())); }

function setActionButtonFace(button, label, symbol) {
    const text = document.createElement("span");
    text.className = "ts-audio-loader__action-label";
    text.textContent = label;
    const glyph = document.createElement("span");
    glyph.className = "ts-audio-loader__action-icon";
    glyph.innerHTML = icon(symbol);
    button.setAttribute("aria-label", label);
    button.replaceChildren(text, glyph);
}

function createActionButton(label, tooltip, symbol) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "ts-audio-loader__button";
    button.title = tooltip;
    setActionButtonFace(button, label, symbol);
    return button;
}
function clamp(value, min, max) { return Math.max(min, Math.min(max, value)); }
function formatSeconds(value) {
    const total = Math.max(0, Number(value) || 0);
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const seconds = total % 60;
    const secondsText = seconds.toFixed(2).padStart(5, "0");
    return hours > 0 ? `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${secondsText}` : `${String(minutes).padStart(2, "0")}:${secondsText}`;
}
export function getWidget(node, name) { return node?.widgets?.find((widget) => widget?.name === name) || node?._tsHiddenWidgets?.[name] || null; }
function hideWidget(node, name) {
    return sharedHideWidget(node, name);
}
function removeDomWidget(node) {
    if (!Array.isArray(node?.widgets)) return;
    for (let index = node.widgets.length - 1; index >= 0; index -= 1) {
        const widget = node.widgets[index];
        if (widget?.name !== DOM_WIDGET_NAME) continue;
        (widget.element || widget.el || widget.container)?.remove?.();
        node.widgets.splice(index, 1);
    }
}
function setWidgetValue(node, name, value) {
    const widget = getWidget(node, name);
    if (widget) {
        widget.value = value;
        if (typeof widget.callback === "function") widget.callback(value);
    }
    node.properties ||= {};
    node.properties[name] = value;
}
function getWidgetValue(node, name, fallback) { return getWidget(node, name)?.value ?? fallback; }
// ComfyUI's own annotation for a file living in one of its media folders.
const SOURCE_ANNOTATION_PATTERN = /\s+\[(input|output|temp)\]$/;
/**
 * Путь внутри папки input — всегда с прямыми косыми.
 *
 * ⚠️ Так его пишет всё остальное: ответ `/upload/image`, маршрут записи этой
 * ноды и сохранённый workflow. Список же файлов до 16.09.2026 приезжал с
 * разделителями системы, и на Windows значение из подпапки
 * (`ts_audio_loader_recordings/take.wav [input]`) не совпадало со своей же
 * опцией (`ts_audio_loader_recordings\take.wav`). Сканер недостающих медиа
 * сравнивает эти строки буквально, снимая только суффикс, — и красил ноду
 * после перезагрузки вкладки, хотя файл лежал на месте. Бэкенд теперь отдаёт
 * прямые косые; эта функция чинит значения, уже сохранённые в графах.
 */
function normalizeSourcePathValue(value) {
    return String(value ?? "").replace(/\\/g, "/");
}

// ComfyUI resolves %Node.widget% by reading the live widget value when queued.
// Expose a derived name without storing a second copy of the selected path.
function addFileStemWidget(node) {
    if (getWidget(node, "file_stem")) return;
    const widget = node.addWidget("text", "file_stem", "", null, { serialize: false });
    widget.hidden = true;
    Object.defineProperty(widget, "value", {
        configurable: true,
        get() {
            const path = normalizeSourcePathValue(getWidgetValue(node, INPUT_SOURCE_PATH, ""));
            const name = path.replace(SOURCE_ANNOTATION_PATTERN, "").split("/").pop();
            const dot = name.lastIndexOf(".");
            const stem = dot > 0 ? name.slice(0, dot) : name;
            return stem.replace(/[. ]+$/, "");
        },
        // Workflow restoration may assign even to a non-serialized widget.
        set() {},
    });
}
/**
 * Показать значение в списке опций виджета, если его там ещё нет.
 *
 * ComfyUI делает то же самое после своей загрузки файла: `/object_info`
 * фронтенд спрашивает при открытии страницы, а файл появляется позже — без
 * этой строки только что загруженный трек считается пропавшим до следующей
 * перезагрузки. В список кладётся имя БЕЗ аннотации: сканер снимает суффикс
 * сам, а выпадающий список остаётся таким же, как у штатных нод.
 */
function rememberSourceOption(node, value) {
    const options = getWidget(node, INPUT_SOURCE_PATH)?.options?.values;
    if (!Array.isArray(options)) return;
    const name = normalizeSourcePathValue(value).replace(SOURCE_ANNOTATION_PATTERN, "");
    if (!name || options.includes(name)) return;
    options.push(name);
}
function readPersistedNumber(node, name, fallback) {
    const widgetValue = getWidget(node, name)?.value;
    if (widgetValue !== undefined && widgetValue !== null && widgetValue !== "") {
        const numeric = Number(widgetValue);
        if (Number.isFinite(numeric)) return numeric;
    }
    const propValue = node?.properties?.[name];
    if (propValue !== undefined && propValue !== null && propValue !== "") {
        const numeric = Number(propValue);
        if (Number.isFinite(numeric)) return numeric;
    }
    return fallback;
}
function readPersistedString(node, name, fallback = "") {
    const widgetValue = getWidget(node, name)?.value;
    if (typeof widgetValue === "string" && widgetValue.length > 0) return widgetValue;
    const propValue = node?.properties?.[name];
    if (typeof propValue === "string" && propValue.length > 0) return propValue;
    return fallback;
}
function scheduleCanvasDirty() { app?.graph?.setDirtyCanvas?.(true, true); }
function playIcon() { return `<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>`; }
function pauseIcon() { return `<svg viewBox="0 0 24 24"><path d="M6 19h4V5H6zm8-14v14h4V5z"/></svg>`; }
function loopIcon() { return `<svg viewBox="0 0 24 24"><path d="M7 7h9.5l-2-2L16 3l5 5-5 5-1.5-2 2-2H7a3 3 0 0 0-3 3v1H2v-1a5 5 0 0 1 5-5zm10 10H7.5l2 2L8 21l-5-5 5-5 1.5 2-2 2H17a3 3 0 0 0 3-3v-1h2v1a5 5 0 0 1-5 5z"/></svg>`; }
// Полоса и треугольник к ней — привычное «к началу» из любого плеера.
function toLoopStartIcon() { return `<svg viewBox="0 0 24 24"><path d="M6 5h2.5v14H6zm13 0v14l-9.5-7z"/></svg>`; }
function isMediaPlaying(media) {
    return Boolean(media && !media.paused && !media.ended && media.currentTime >= 0);
}

export function setupAudioLoader(node) {
    if (!node || typeof node.addDOMWidget !== "function") return;
    const L = pickLocaleStrings(STRINGS);
    const nodeName = node.type || node.comfyClass || "";
    const isSaver = nodeName === SAVER_NODE_NAME;
    const isPreviewNode = isSaver || nodeName === PREVIEW_NODE_NAME;
    const paneMinHeight = isPreviewNode ? MIN_NODE_HEIGHT_PREVIEW : MIN_NODE_HEIGHT_LOADER;
    const nodeMinHeight = isSaver ? MIN_NODE_HEIGHT_SAVER : paneMinHeight;
    if (typeof node._tsAudioLoaderCleanup === "function") node._tsAudioLoaderCleanup();
    removeDomWidget(node);
    ensureStyles();
    hideWidget(node, INPUT_CROP_START);
    hideWidget(node, INPUT_CROP_END);
    if (!isPreviewNode) {
        hideWidget(node, INPUT_MODE);
    } else {
        hideWidget(node, INPUT_PREVIEW_STATE);
    }
    node.resizable = true;
    node.size = [
        Math.max(Number(node.size?.[0]) || DEFAULT_NODE_SIZE[0], MIN_NODE_WIDTH),
        isSaver ? nodeMinHeight : Math.max(Number(node.size?.[1]) || nodeMinHeight, nodeMinHeight),
    ];
    node.min_size = [MIN_NODE_WIDTH, nodeMinHeight];

    const state = {
        mode: String(getWidgetValue(node, INPUT_MODE, "load") || "load"),
        sourcePath: normalizeSourcePathValue(getWidgetValue(node, INPUT_SOURCE_PATH, "")),
        recordedPath: "",
        cropStart: readPersistedNumber(node, INPUT_CROP_START, 0),
        cropEnd: readPersistedNumber(node, INPUT_CROP_END, -1),
        isLooping: Boolean(node.properties?.ts_audio_loader_loop ?? false),
        duration: 0, sampleRate: 0, channels: 0, mediaType: "audio", peaks: [], filename: "",
        status: isPreviewNode ? L.statusPreviewIdle : L.statusChooseFile,
        isLoading: false, isRecording: false, recordingObjectUrl: null,
        dragMode: null, dragAnchorSeconds: 0, dragStartLeft: 0, dragStartRight: 0, rafId: 0, mediaReady: false,
        zoom: clamp(Number(node.properties?.[PROP_ZOOM]) || 1, MIN_ZOOM, MAX_ZOOM),
        viewStartSeconds: Math.max(0, Number(node.properties?.[PROP_VIEW_START]) || 0),
    };

    let metadataRequest = 0;
    let disposed = false;

    // Нода, поднятая сразу из сохранённого графа (rehydrate до неё не дойдёт —
    // см. loadedGraphNode), тоже обязана получить путь в общем написании.
    if (!isPreviewNode && state.sourcePath) {
        if (state.sourcePath !== getWidgetValue(node, INPUT_SOURCE_PATH, "")) {
            setWidgetValue(node, INPUT_SOURCE_PATH, state.sourcePath);
        }
        rememberSourceOption(node, state.sourcePath);
    }

    // ⚠️ Пока идёт восстановление workflow, присваивание source_path НЕ должно
    // тянуть за собой сброс режима. Замерено (2026-09-11): миграция старого
    // графа выставляла mode='record', затем restore source_path будил
    // onSourceChanged → mode форсился в 'load' и syncWidgets затирал stash и
    // properties устаревшим состоянием — сохранённый режим пропадал молча.
    // Флаг держится от создания ноды до конца rehydrate (для загруженного
    // графа) или до ближайшего кадра (для только что брошенной ноды, где
    // rehydrate не вызывается). После — onSourceChanged работает как прежде:
    // выбор файла человеком по-прежнему переводит ноду в 'load'.
    let restoringWorkflow = true;

    // Подключён ли сокет `path` (только у загрузчика) и какой файл пришёл по
    // нему последним. Объявлено до первого updateText.
    let wired = { linked: false, file: "" };
    if (!isPreviewNode) {
        watchWiredSource(node, "path", (next) => {
            wired = next;
            // Функции ниже объявлены через function и поднимаются, но сама
            // разметка появляется позже: первый вызов приходит через кадр.
            updateText();
        });
    }

    const container = document.createElement("div");
    container.className = `${TS_UI_CLASS} ts-audio-loader`;
    if (isSaver) container.classList.add("ts-audio-saver");
    const topbar = document.createElement("div");
    topbar.className = "ts-audio-loader__topbar";
    const actions = document.createElement("div");
    actions.className = "ts-audio-loader__actions";
    let loadButton = null;
    let recordButton = null;
    if (!isPreviewNode) {
        const sourceActions = document.createElement("div");
        sourceActions.className = "ts-audio-loader__actions ts-audio-loader__source-actions";
        loadButton = createActionButton(L.loadAudio, L.loadAudioTitle, "upload");
        loadButton.classList.add("is-primary");
        recordButton = createActionButton(L.startRecord, L.startRecordTitle, "microphone");
        sourceActions.append(loadButton, recordButton);
        topbar.append(sourceActions);
    }
    const resetCropButton = createActionButton(L.resetCrop, L.resetCropTitle, "resetTrim");
    actions.append(resetCropButton);

    const zoomGroup = document.createElement("div");
    zoomGroup.className = "ts-audio-loader__zoom-group";
    const zoomOutButton = document.createElement("button");
    zoomOutButton.type = "button";
    zoomOutButton.className = "ts-audio-loader__zoom-btn";
    zoomOutButton.textContent = "−"; // U+2212 MINUS SIGN
    zoomOutButton.title = L.zoomOutTitle;
    const zoomLabel = document.createElement("span");
    zoomLabel.className = "ts-audio-loader__zoom-label";
    zoomLabel.textContent = "1.0×"; // U+00D7 MULTIPLICATION SIGN
    const zoomInButton = document.createElement("button");
    zoomInButton.type = "button";
    zoomInButton.className = "ts-audio-loader__zoom-btn";
    zoomInButton.textContent = "+";
    zoomInButton.title = L.zoomInTitle;
    const zoomFitButton = document.createElement("button");
    zoomFitButton.type = "button";
    zoomFitButton.className = "ts-audio-loader__zoom-btn";
    zoomFitButton.textContent = L.fit;
    zoomFitButton.title = L.fitTitle;
    zoomGroup.append(zoomOutButton, zoomLabel, zoomInButton, zoomFitButton);
    actions.append(zoomGroup);
    const fullscreenButton = document.createElement("button");
    fullscreenButton.type = "button";
    fullscreenButton.className = "ts-ui-btn ts-ui-btn--icon ts-audio-loader__fullscreen";
    fullscreenButton.title = L.fullscreen;
    fullscreenButton.setAttribute("aria-label", L.fullscreen);
    fullscreenButton.innerHTML = icon("fullscreen");
    let fullscreen = null;
    fullscreenButton.addEventListener("click", () => {
        if (fullscreen?.isOpen()) return;
        const host = container.parentElement;
        container.classList.add("ts-audio-loader--fullscreen");
        fullscreen = openFullscreenOverlay(container, {
            label: node.title || nodeName,
            trigger: fullscreenButton,
            closeTitle: L.closeFullscreen,
            onKey: (event, { typing = false } = {}) => {
                if (typing || event.code !== "Space") return;
                event.preventDefault();
                event.stopPropagation();
                if (!event.repeat) void togglePlay();
            },
            onClose: () => {
                fullscreen = null;
                container.classList.remove("ts-audio-loader--fullscreen");
                if (!disposed && host?.isConnected) host.appendChild(container);
            },
        });
    });
    let colorPicker;
    let refreshSwatch;
    if (isSaver) {
        const presets = [
            ["#52b8e8", "Sky", "Небо"], ["#81c7b2", "Mint", "Мята"],
            ["#a8c68c", "Sage", "Шалфей"], ["#e7c67d", "Honey", "Мёд"],
            ["#e7a086", "Peach", "Персик"], ["#d88fa7", "Rose", "Роза"],
            ["#b29bd8", "Lilac", "Сирень"], ["#869ed8", "Periwinkle", "Барвинок"],
        ];
        const trigger = document.createElement("button");
        trigger.type = "button";
        trigger.className = "ts-audio-loader__swatch";
        trigger.title = L.waveformColor;
        trigger.setAttribute("aria-label", L.waveformColor);
        const palette = document.createElement("div");
        palette.className = "ts-audio-loader__palette";
        palette.popover = "auto";
        trigger.popoverTargetElement = palette;
        palette.addEventListener("beforetoggle", (event) => {
            if (event.newState !== "open") return;
            const rect = trigger.getBoundingClientRect();
            palette.style.left = Math.max(4, Math.min(rect.left, window.innerWidth - 144)) + "px";
            palette.style.top = (rect.bottom + 116 <= window.innerHeight ? rect.bottom + 4 : Math.max(4, rect.top - 112)) + "px";
        });
        colorPicker = document.createElement("input");
        colorPicker.type = "color";
        colorPicker.title = L.waveformColor;
        colorPicker.setAttribute("aria-label", L.waveformColor);
        const commit = () => {
            node.properties.waveform_color = colorPicker.value;
            refreshSwatch();
            drawWaveform();
            node.graph?.change?.();
        };
        for (const [value, en, ru] of presets) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = trigger.className;
            button.dataset.color = value;
            button.style.setProperty("--swatch", value);
            button.title = getUiLanguage() === "ru" ? ru : en;
            button.setAttribute("aria-label", button.title);
            button.addEventListener("click", () => {
                colorPicker.value = value;
                commit();
                palette.hidePopover();
                trigger.focus();
            });
            palette.append(button);
        }
        const custom = document.createElement("label");
        custom.className = "ts-audio-loader__custom";
        custom.append(L.customColor, colorPicker);
        colorPicker.addEventListener("input", commit);
        palette.append(custom);
        refreshSwatch = () => {
            colorPicker.value = node.properties?.waveform_color || presets[0][0];
            trigger.style.setProperty("--swatch", colorPicker.value);
            for (const button of palette.querySelectorAll("[data-color]")) {
                button.setAttribute("aria-pressed", String(button.dataset.color === colorPicker.value));
            }
        };
        refreshSwatch();
        topbar.append(trigger, palette);
        addAudioExportSettings(node, topbar, L);
    }
    topbar.append(actions, fullscreenButton);

    const meta = document.createElement("div");
    meta.className = "ts-audio-loader__meta";
    const fileLabel = document.createElement("div");
    fileLabel.className = "ts-audio-loader__file";
    fileLabel.textContent = L.noFile;
    const stats = document.createElement("div");
    stats.className = "ts-audio-loader__stats";
    const statusLabel = document.createElement("div");
    statusLabel.className = "ts-audio-loader__status";
    statusLabel.textContent = state.status;
    meta.append(fileLabel, stats, statusLabel);

    const waveWrap = document.createElement("div");
    waveWrap.className = "ts-audio-loader__wave-wrap";
    const canvas = document.createElement("canvas");
    canvas.className = "ts-audio-loader__canvas";
    const empty = document.createElement("div");
    empty.className = "ts-audio-loader__empty";
    empty.textContent = state.status;
    const audioEl = document.createElement("audio");
    audioEl.className = "ts-audio-loader__hidden-media";
    audioEl.preload = "metadata";
    const videoEl = document.createElement("video");
    videoEl.className = "ts-audio-loader__hidden-media";
    videoEl.preload = "metadata";
    const fileInput = !isPreviewNode ? document.createElement("input") : null;
    if (fileInput) {
        fileInput.className = "ts-audio-loader__hidden-input";
        fileInput.type = "file";
        fileInput.accept = MEDIA_UPLOAD_ACCEPT;
        waveWrap.append(canvas, empty, audioEl, videoEl, fileInput);
    } else {
        waveWrap.append(canvas, empty, audioEl, videoEl);
    }

    const scrollbar = document.createElement("div");
    scrollbar.className = "ts-audio-loader__scrollbar";
    const scrollbarThumb = document.createElement("div");
    scrollbarThumb.className = "ts-audio-loader__scrollbar-thumb";
    scrollbar.append(scrollbarThumb);

    const bottom = document.createElement("div");
    bottom.className = "ts-audio-loader__bottom";
    const transport = document.createElement("div");
    transport.className = "ts-audio-loader__transport";
    const toLoopStartButton = document.createElement("button");
    toLoopStartButton.type = "button";
    toLoopStartButton.className = "ts-audio-loader__play";
    toLoopStartButton.innerHTML = toLoopStartIcon();
    toLoopStartButton.title = L.toLoopStartTitle;
    toLoopStartButton.setAttribute("aria-label", L.toLoopStartTitle);
    const playButton = document.createElement("button");
    playButton.type = "button";
    playButton.className = "ts-audio-loader__play";
    playButton.innerHTML = playIcon();
    playButton.title = L.playTitle;
    playButton.setAttribute("aria-label", L.playTitle);
    const loopButton = document.createElement("button");
    loopButton.type = "button";
    loopButton.className = "ts-audio-loader__play";
    loopButton.innerHTML = loopIcon();
    loopButton.title = L.loopTitle;
    loopButton.setAttribute("aria-label", L.loopTitle);
    const timelineLabel = document.createElement("div");
    timelineLabel.className = "ts-audio-loader__timeline";
    timelineLabel.textContent = "00:00.00 / 00:00.00";
    transport.append(toLoopStartButton, playButton, loopButton, timelineLabel);
    const cropLabel = document.createElement("div");
    cropLabel.className = "ts-audio-loader__crop";
    const cropFullLabel = document.createElement("span");
    cropFullLabel.className = "ts-audio-loader__crop-full";
    const cropCompactLabel = document.createElement("span");
    cropCompactLabel.className = "ts-audio-loader__crop-compact";
    cropLabel.append(cropFullLabel, cropCompactLabel);
    bottom.append(transport, cropLabel);
    container.append(topbar, meta, waveWrap, scrollbar, bottom);

    stopPropagation(container, ["pointerdown", "pointerup", "mousedown", "mouseup", "mousemove", "wheel", "click", "dblclick", "contextmenu"]);
    const widgetOptions = { serialize: false, hideOnZoom: false };
    // ⚠️ Границы ставятся В ОБОИХ режимах, и это не упрощение.
    //
    // DOM-виджеты в новых сборках ComfyUI обслуживает DOMWidgetImpl и в
    // классическом рендерере тоже, поэтому путь getMin/getMaxHeight верен для
    // обоих. Ровно так же поступает общий хелпер js/_dom_widget.js — см. его
    // комментарий про «intentional and load-bearing».
    {
        // Floor is per node; ceiling is a constant, like the shared helper's.
        // The pane then takes the whole slot the node leaves below its chrome
        // and follows a user resize exactly (measured in Nodes 1.0: node 420 ->
        // pane 310, node 900 -> pane 790 — a constant 110px of real chrome).
        // A ceiling derived from node.height instead would need a chrome
        // estimate, and one number cannot fit both nodes.
        //
        // A constant ceiling is only safe because nothing in the pane can grow
        // its own min-content: the waveform canvas is positioned absolute (see
        // .ts-audio-loader__canvas) and every in-flow row is nowrap. Otherwise
        // the layout would grow the node to fit content with nothing to stop it.
        widgetOptions.getMinHeight = () => isSaver ? MIN_PANE_HEIGHT_SAVER : paneMinHeight - HEADER_FOOTER_HEIGHT;
        widgetOptions.getMaxHeight = () => MAX_PANE_HEIGHT;
        widgetOptions.afterResize = () => { syncDomSize(); updateScrollbar(); drawWaveform(); };
    }
    const domWidget = node.addDOMWidget(DOM_WIDGET_NAME, "div", container, widgetOptions);
    const domWidgetEl = domWidget?.element || domWidget?.el || domWidget?.container;

    // ⚠️ НЕ НАЗНАЧАТЬ domWidget.computeSize — ни в каком режиме.
    //
    // Раньше здесь стояла своя computeSize «для классического рендерера».
    // В новых сборках ComfyUI это выталкивает DOM-виджет в фиксированную ветку
    // computeLayoutSize (CLAUDE.md §12.5.1) и даёт неограниченный рост высоты:
    // замерено в Nodes 1.0 перетаскиванием мыши — сужение 880->500 растило ноду
    // 420->660, со снятым назначением 420->420. В Nodes 2.0 дефекта не было,
    // поэтому он и выглядел как недавняя регрессия «только в обычном режиме».

    function getActiveMedia() { return state.mediaType === "video" ? videoEl : audioEl; }
    function getSelectionBounds() {
        const duration = Math.max(0, state.duration);
        const left = clamp(state.cropStart || 0, 0, duration);
        let right = Number.isFinite(state.cropEnd) && state.cropEnd > left ? state.cropEnd : duration;
        right = clamp(right, left, duration);
        return { left, right };
    }
    function getViewSeconds() {
        if (state.duration <= 0) return 0;
        return state.duration / Math.max(MIN_ZOOM, state.zoom);
    }
    function getViewEndSeconds() {
        return state.viewStartSeconds + getViewSeconds();
    }
    function clampViewStart() {
        // Skip clamping until duration is known — otherwise a restored
        // viewStart from node.properties would be zeroed by maxStart=0 during
        // tab-switch rehydrate (state.duration is 0 before fetchMetadata
        // resolves), then applyMediaPayload would re-clamp the already-lost 0.
        if (state.duration <= 0) return;
        const viewSeconds = getViewSeconds();
        const maxStart = Math.max(0, state.duration - viewSeconds);
        state.viewStartSeconds = clamp(state.viewStartSeconds || 0, 0, maxStart);
    }
    function persistViewport() {
        node.properties ||= {};
        node.properties[PROP_ZOOM] = state.zoom;
        node.properties[PROP_VIEW_START] = state.viewStartSeconds;
    }
    function secondsToX(seconds, drawWidth) {
        const viewSeconds = getViewSeconds();
        if (viewSeconds <= 0 || drawWidth <= 0) return 0;
        return ((seconds - state.viewStartSeconds) / viewSeconds) * drawWidth;
    }
    function xToSeconds(x, drawWidth) {
        const viewSeconds = getViewSeconds();
        if (drawWidth <= 0) return state.viewStartSeconds;
        return state.viewStartSeconds + (x / drawWidth) * viewSeconds;
    }
    function setZoom(nextZoom, anchorSeconds = null) {
        if (state.duration <= 0) {
            state.zoom = MIN_ZOOM;
            state.viewStartSeconds = 0;
            persistViewport();
            updateZoomControls();
            updateScrollbar();
            drawWaveform();
            return;
        }
        const oldZoom = Math.max(MIN_ZOOM, state.zoom);
        const clampedNext = clamp(nextZoom, MIN_ZOOM, MAX_ZOOM);
        if (Math.abs(clampedNext - oldZoom) < 1e-6) return;
        if (anchorSeconds !== null && Number.isFinite(anchorSeconds)) {
            const oldViewSeconds = state.duration / oldZoom;
            const anchorFraction = oldViewSeconds > 0
                ? (anchorSeconds - state.viewStartSeconds) / oldViewSeconds
                : 0.5;
            const newViewSeconds = state.duration / clampedNext;
            state.viewStartSeconds = anchorSeconds - anchorFraction * newViewSeconds;
        }
        state.zoom = clampedNext;
        clampViewStart();
        persistViewport();
        updateZoomControls();
        updateScrollbar();
        drawWaveform();
    }
    function setViewStart(nextSeconds) {
        const before = state.viewStartSeconds;
        state.viewStartSeconds = nextSeconds;
        clampViewStart();
        if (Math.abs(state.viewStartSeconds - before) < 1e-6) return;
        persistViewport();
        updateScrollbar();
        drawWaveform();
    }
    function resetViewport() {
        state.zoom = MIN_ZOOM;
        state.viewStartSeconds = 0;
        persistViewport();
        updateZoomControls();
        updateScrollbar();
        drawWaveform();
    }
    function updateZoomControls() {
        const zoomText = state.zoom >= 10 ? `${Math.round(state.zoom)}×` : `${state.zoom.toFixed(1)}×`;
        zoomLabel.textContent = zoomText;
        const hasMedia = state.duration > 0;
        zoomInButton.disabled = !hasMedia || state.zoom >= MAX_ZOOM - 1e-3;
        zoomOutButton.disabled = !hasMedia || state.zoom <= MIN_ZOOM + 1e-3;
        zoomFitButton.disabled = !hasMedia || (state.zoom <= MIN_ZOOM + 1e-3 && state.viewStartSeconds <= 1e-3);
    }
    function updateScrollbar() {
        const viewSeconds = getViewSeconds();
        if (state.duration <= 0 || state.zoom <= MIN_ZOOM + 1e-3 || viewSeconds >= state.duration - 1e-3) {
            scrollbar.classList.remove("is-active");
            return;
        }
        scrollbar.classList.add("is-active");
        const trackWidth = scrollbar.clientWidth || 1;
        const thumbWidth = clamp(trackWidth / Math.max(MIN_ZOOM, state.zoom), SCROLL_THUMB_MIN_PX, trackWidth);
        const maxThumbLeft = Math.max(0, trackWidth - thumbWidth);
        const maxStart = Math.max(0, state.duration - viewSeconds);
        const thumbLeft = maxStart > 0 ? (state.viewStartSeconds / maxStart) * maxThumbLeft : 0;
        scrollbarThumb.style.left = `${thumbLeft}px`;
        scrollbarThumb.style.width = `${thumbWidth}px`;
    }
    function syncDomSize() {
        const width = Math.max(MIN_NODE_WIDTH, Number(node.size?.[0]) || DEFAULT_NODE_SIZE[0]);
        const height = Math.max(nodeMinHeight, Number(node.size?.[1]) || DEFAULT_NODE_SIZE[1]);
        node.size = [width, height];
        if (domWidgetEl) {
            domWidgetEl.style.width = "100%";
            domWidgetEl.style.overflow = "hidden";
            // Never write an explicit pixel height on the element. In V2 Vue owns
            // the slot (getMin/getMaxHeight) and in V1 LiteGraph sizes it from the
            // widget's computeSize (last_y based); an explicit height fought both
            // — V2 grew on tab switch, V1 mismatched the slot and clipped/gapped.
            domWidgetEl.style.height = "";
        }
        container.style.width = "100%";
        container.style.height = "100%";
    }
    function isAnyMediaPlaying() {
        return isMediaPlaying(audioEl) || isMediaPlaying(videoEl);
    }
    function pauseAllMedia() {
        [audioEl, videoEl].forEach((media) => {
            if (!media) return;
            try { media.pause(); } catch {}
        });
    }
    function updateModeButtons() {
        if (!recordButton) return;
        const label = state.isRecording ? L.stopRecord : L.startRecord;
        if (recordButton.getAttribute("aria-label") === label) return;
        recordButton.classList.toggle("is-danger", state.isRecording);
        recordButton.title = state.isRecording ? L.stopRecord : L.startRecordTitle;
        setActionButtonFace(recordButton, label, state.isRecording ? "stop" : "microphone");
    }
    function updateCanvasCursor(pointerSeconds = null) {
        if (state.dragMode === "left" || state.dragMode === "right") {
            canvas.style.cursor = HANDLE_ACTIVE_CURSOR;
            return;
        }
        if (pointerSeconds != null && state.duration > 0 && hitTestHandle(pointerSeconds)) {
            canvas.style.cursor = HANDLE_CURSOR;
            return;
        }
        canvas.style.cursor = DEFAULT_WAVE_CURSOR;
    }
    function updateText() {
        fileLabel.textContent = state.filename || L.noFile;
        statusLabel.textContent = state.status;
        if (isSaver) {
            meta.toggleAttribute("data-alert", state.status === L.autoplayBlocked || state.status === L.codecUnavailable);
        }
        // Файл с провода (TS Batch Source) главнее выбранного в ноде.
        if (wired.linked) {
            fileLabel.textContent = L.wiredName(wired.file);
            statusLabel.textContent = L.wiredStatus;
        }
        fileLabel.title = fileLabel.textContent;
        statusLabel.title = statusLabel.textContent;
        empty.textContent = state.isLoading ? L.loadingWaveform : state.status;
        empty.style.display = state.peaks.length > 0 ? "none" : "flex";
        const activeMedia = getActiveMedia();
        timelineLabel.textContent = `${formatSeconds(activeMedia?.currentTime || 0)} / ${formatSeconds(state.duration)}`;
        const bounds = getSelectionBounds();
        const from = formatSeconds(bounds.left);
        const to = formatSeconds(bounds.right);
        const length = formatSeconds(Math.max(0, bounds.right - bounds.left));
        cropFullLabel.textContent = state.duration > 0 ? L.cropRange(from, to, length) : L.cropFull;
        cropCompactLabel.textContent = state.duration > 0 ? `${from}–${to} · ${length}` : L.cropFull;
        cropLabel.title = cropFullLabel.textContent;
        stats.innerHTML = "";
        const items = [];
        if (state.mediaType) items.push(state.mediaType === "video" ? L.statsVideoAudio : L.statsAudio);
        if (state.sampleRate) items.push(L.statsHz(state.sampleRate));
        if (state.channels) items.push(L.statsCh(state.channels));
        if (state.duration) items.push(formatSeconds(state.duration));
        items.forEach((item) => {
            const span = document.createElement("span");
            span.textContent = item;
            stats.appendChild(span);
        });
        playButton.innerHTML = isAnyMediaPlaying() ? pauseIcon() : playIcon();
        loopButton.classList.toggle("is-active", state.isLooping);
        loopButton.setAttribute("aria-pressed", String(state.isLooping));
        updateModeButtons();
    }
    function syncWidgets() {
        if (!isPreviewNode) {
            setWidgetValue(node, INPUT_MODE, state.mode);
            setWidgetValue(node, INPUT_SOURCE_PATH, state.sourcePath);
            rememberSourceOption(node, state.sourcePath);
        }
        setWidgetValue(node, INPUT_CROP_START, Number(state.cropStart || 0));
        const bounds = getSelectionBounds();
        const storedEnd = state.duration > 0 && bounds.right >= state.duration - 0.01 ? -1 : Number(bounds.right);
        state.cropEnd = storedEnd;
        setWidgetValue(node, INPUT_CROP_END, storedEnd);
        node.properties.ts_audio_loader_loop = state.isLooping;
        scheduleCanvasDirty();
    }
    function persistPreviewState(payload) {
        if (!isPreviewNode) return;
        setWidgetValue(node, INPUT_PREVIEW_STATE, JSON.stringify(payload));
    }
    function clearRecordingObjectUrl() {
        if (!state.recordingObjectUrl) return;
        URL.revokeObjectURL(state.recordingObjectUrl);
        state.recordingObjectUrl = null;
    }
    function applyMediaPayload(payload, options = {}) {
        const mediaPath = String(payload?.saved_audio?.filename || payload?.preview_path || payload?.filepath || "");
        clearRecordingObjectUrl();
        state.duration = Number(payload?.duration_seconds || 0);
        state.sampleRate = Number(payload?.sample_rate || 0);
        state.channels = Number(payload?.channels || 0);
        state.peaks = Array.isArray(payload?.peaks) ? payload.peaks : [];
        state.filename = payload?.filename || (mediaPath ? mediaPath.split("/").pop() : "") || L.incomingAudio;
        state.mediaType = payload?.media_type || "audio";
        state.status = state.peaks.length > 0 ? L.dragHint : L.mediaLoaded;
        state.mediaReady = Boolean(mediaPath);
        if (!mediaPath) {
            audioEl.removeAttribute("src");
            videoEl.removeAttribute("src");
            audioEl.load();
            videoEl.load();
            updateText();
            drawWaveform();
            return;
        }
        const mediaUrl = payload.saved_audio
            ? api.apiURL(`/view?${new URLSearchParams(payload.saved_audio)}`)
            : api.apiURL(`${ROUTE_BASE}/view?filepath=${encodeURIComponent(mediaPath)}`);
        if (state.mediaType === "video") {
            videoEl.src = mediaUrl;
            videoEl.load();
            audioEl.removeAttribute("src");
            audioEl.load();
        } else {
            audioEl.src = mediaUrl;
            audioEl.load();
            videoEl.removeAttribute("src");
            videoEl.load();
        }
        if (state.duration > 0) {
            if (!Number.isFinite(state.cropStart) || state.cropStart < 0 || state.cropStart >= state.duration) {
                state.cropStart = 0;
                state.cropEnd = -1;
            } else if (state.cropEnd > 0) {
                if (state.cropEnd > state.duration || state.cropEnd <= state.cropStart) {
                    state.cropEnd = -1;
                }
            }
        }
        if (options.persist !== false) {
            persistPreviewState(payload);
        }
        clampViewStart();
        updateZoomControls();
        updateScrollbar();
        syncWidgets();
        updateText();
        drawWaveform();
    }
    function restorePreviewState() {
        if (!isPreviewNode) return;
        const raw = readPersistedString(node, INPUT_PREVIEW_STATE, "");
        if (!raw) return;
        try {
            const payload = JSON.parse(raw);
            applyMediaPayload(payload, { persist: false });
        } catch {}
    }
    function resizeCanvas() {
        const rect = canvas.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        const width = Math.max(1, Math.floor(rect.width * dpr));
        const height = Math.max(1, Math.floor(rect.height * dpr));
        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
        }
        return { width, height, dpr };
    }
    function drawWaveform() {
        const { width, height, dpr } = resizeCanvas();
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        // Canvas cannot read CSS variables, so the shared palette is resolved
        // to concrete colours here. getThemeColors caches internally, so
        // calling it once per frame is cheap.
        const colors = getThemeColors();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, width, height);
        ctx.scale(dpr, dpr);
        const drawWidth = width / dpr;
        const drawHeight = height / dpr;
        const midY = drawHeight / 2;
        ctx.fillStyle = colors.sunken;
        ctx.fillRect(0, 0, drawWidth, drawHeight);
        ctx.strokeStyle = colors.faint;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, midY);
        ctx.lineTo(drawWidth, midY);
        ctx.stroke();
        if (!state.peaks.length || state.duration <= 0) {
            updateText();
            return;
        }
        clampViewStart();
        const viewSeconds = getViewSeconds();
        const viewStart = state.viewStartSeconds;
        const viewEnd = viewStart + viewSeconds;
        const bounds = getSelectionBounds();
        const selectionStartX = secondsToX(bounds.left, drawWidth);
        const selectionEndX = secondsToX(bounds.right, drawWidth);
        const dimStartX = clamp(selectionStartX, 0, drawWidth);
        const dimEndX = clamp(selectionEndX, 0, drawWidth);
        // Deliberate literal: this is the dimming scrim over the un-selected
        // audio. "Dimmed" means dark in both themes, so it must not follow the
        // palette (see js/_theme.js --ts-scrim, same reasoning).
        ctx.fillStyle = "rgba(0, 0, 0, 0.28)";
        if (dimStartX > 0) ctx.fillRect(0, 0, dimStartX, drawHeight);
        if (dimEndX < drawWidth) ctx.fillRect(dimEndX, 0, drawWidth - dimEndX, drawHeight);

        // The bars themselves live in js/_media/_wave.js — the Prompt Designer
        // draws the same waveform, and two hand-written copies of it drifted
        // apart into two different-looking programs.
        drawPeakBars(ctx, {
            peaks: state.peaks, duration: state.duration,
            x: 0, y: 0, width: drawWidth, height: drawHeight,
            viewStart, viewEnd, selection: bounds,
            colors: colorPicker ? { ...colors, accent: colorPicker.value } : colors, baseline: false,
        });

        const selectionWidth = Math.max(0, dimEndX - dimStartX);
        if (selectionWidth > 0) {
            // getThemeColors resolves opaque colours only, so the selection
            // wash keeps its original 0.14 strength via globalAlpha instead of
            // a baked rgba() literal (same approach as the LaMa mask overlay).
            ctx.save();
            ctx.globalAlpha = 0.14;
            ctx.fillStyle = colors.accent;
            ctx.fillRect(dimStartX, 0, selectionWidth, drawHeight);
            ctx.restore();
        }

        ctx.strokeStyle = colors.accent;
        ctx.lineWidth = 2;
        ctx.beginPath();
        const leftInView = bounds.left >= viewStart && bounds.left <= viewEnd;
        const rightInView = bounds.right >= viewStart && bounds.right <= viewEnd;
        if (leftInView) { ctx.moveTo(selectionStartX, 0); ctx.lineTo(selectionStartX, drawHeight); }
        if (rightInView) { ctx.moveTo(selectionEndX, 0); ctx.lineTo(selectionEndX, drawHeight); }
        ctx.stroke();
        ctx.fillStyle = colors.accentStrong;
        if (leftInView) ctx.fillRect(selectionStartX - 2, 12, 4, drawHeight - 24);
        if (rightInView) ctx.fillRect(selectionEndX - 2, 12, 4, drawHeight - 24);

        const playheadSec = getActiveMedia()?.currentTime || 0;
        if (playheadSec >= viewStart && playheadSec <= viewEnd) {
            const playheadX = secondsToX(playheadSec, drawWidth);
            ctx.strokeStyle = colors.text;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(playheadX, 0); ctx.lineTo(playheadX, drawHeight);
            ctx.stroke();
        }
        updateText();
    }
    function scheduleDrawLoop() {
        if (state.rafId) cancelAnimationFrame(state.rafId);
        const tick = () => {
            drawWaveform();
            if (getActiveMedia()?.paused === false) state.rafId = requestAnimationFrame(tick);
            else state.rafId = 0;
        };
        state.rafId = requestAnimationFrame(tick);
    }
    async function fetchMetadata(filepath) {
        const request = ++metadataRequest;
        const isCurrent = () => !disposed && request === metadataRequest;
        if (disposed) return;
        if (!filepath) {
            state.isLoading = false;
            state.peaks = [];
            state.duration = 0;
            state.sampleRate = 0;
            state.channels = 0;
            state.filename = "";
            state.status = isPreviewNode ? L.statusPreviewIdle : L.statusChooseFile;
            state.mediaType = "audio";
            state.mediaReady = false;
            audioEl.removeAttribute("src");
            videoEl.removeAttribute("src");
            audioEl.load();
            videoEl.load();
            updateZoomControls();
            updateScrollbar();
            updateText();
            drawWaveform();
            return;
        }
        state.isLoading = true;
        state.status = L.loadingWaveform;
        updateText();
        try {
            const response = await api.fetchApi(`${ROUTE_BASE}/metadata?filepath=${encodeURIComponent(filepath)}`);
            const payload = await response.json();
            if (!isCurrent()) return;
            if (!response.ok) throw new Error(payload?.error || L.metadataFailed);
            applyMediaPayload(payload, { persist: false });
        } catch (error) {
            if (!isCurrent()) return;
            state.peaks = [];
            state.duration = 0;
            state.sampleRate = 0;
            state.channels = 0;
            state.filename = filepath.split("/").pop() || filepath;
            state.status = error?.message || L.mediaFailed;
        } finally {
            if (isCurrent()) {
                state.isLoading = false;
                updateZoomControls();
                updateScrollbar();
                updateText();
                drawWaveform();
            }
        }
    }
    function buildAnnotatedPath(uploadPayload) {
        const filename = String(uploadPayload?.name || "").trim();
        const uploadType = String(uploadPayload?.type || "input").trim() || "input";
        const subfolder = String(uploadPayload?.subfolder || "").trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
        if (!filename) return "";
        return subfolder ? `${subfolder}/${filename} [${uploadType}]` : `${filename} [${uploadType}]`;
    }
    async function uploadSelectedSource(file) {
        const form = new FormData();
        form.append("image", file, file.name);
        form.append("type", "input");
        const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload?.error || payload?.message || L.uploadFailed);
        return buildAnnotatedPath(payload);
    }
    async function chooseSourceFile(file) {
        if (!fileInput) return;
        if (!file) return;
        state.isLoading = true;
        state.status = L.uploadingMedia;
        updateText();
        try {
            const uploadedPath = await uploadSelectedSource(file);
            if (!uploadedPath) throw new Error(L.uploadFailed);
            state.mode = "load";
            state.sourcePath = uploadedPath;
            state.recordedPath = "";
            state.cropStart = 0;
            state.cropEnd = -1;
            state.zoom = MIN_ZOOM;
            state.viewStartSeconds = 0;
            persistViewport();
            syncWidgets();
            await fetchMetadata(state.sourcePath);
        } catch (error) {
            state.status = error?.message || L.uploadMediaFailed;
            updateText();
        } finally {
            fileInput.value = "";
            state.isLoading = false;
            updateText();
        }
    }
    let mediaStream = null;
    let mediaRecorder = null;
    let recordChunks = [];
    async function decodeAudioBlob(blob) {
        const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
        if (!AudioContextCtor) throw new Error("AudioContext unavailable.");
        const audioContext = new AudioContextCtor();
        try {
            const arrayBuffer = await blob.arrayBuffer();
            return await audioContext.decodeAudioData(arrayBuffer.slice(0));
        } finally {
            await audioContext.close().catch(() => {});
        }
    }
    function audioBufferToWavBlob(audioBuffer) {
        const channelCount = Math.max(1, audioBuffer.numberOfChannels || 1);
        const sampleRate = Math.max(1, audioBuffer.sampleRate || 44100);
        const frameCount = Math.max(0, audioBuffer.length || 0);
        const bytesPerSample = 2;
        const blockAlign = channelCount * bytesPerSample;
        const dataSize = frameCount * blockAlign;
        const buffer = new ArrayBuffer(44 + dataSize);
        const view = new DataView(buffer);
        let offset = 0;
        const writeString = (value) => {
            for (let index = 0; index < value.length; index += 1) {
                view.setUint8(offset, value.charCodeAt(index));
                offset += 1;
            }
        };
        writeString("RIFF");
        view.setUint32(offset, 36 + dataSize, true); offset += 4;
        writeString("WAVE");
        writeString("fmt ");
        view.setUint32(offset, 16, true); offset += 4;
        view.setUint16(offset, 1, true); offset += 2;
        view.setUint16(offset, channelCount, true); offset += 2;
        view.setUint32(offset, sampleRate, true); offset += 4;
        view.setUint32(offset, sampleRate * blockAlign, true); offset += 4;
        view.setUint16(offset, blockAlign, true); offset += 2;
        view.setUint16(offset, bytesPerSample * 8, true); offset += 2;
        writeString("data");
        view.setUint32(offset, dataSize, true); offset += 4;
        const channels = [];
        for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
            channels.push(audioBuffer.getChannelData(channelIndex));
        }
        for (let frameIndex = 0; frameIndex < frameCount; frameIndex += 1) {
            for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
                const sample = clamp(channels[channelIndex][frameIndex] || 0, -1, 1);
                const pcm = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
                view.setInt16(offset, Math.round(pcm), true);
                offset += 2;
            }
        }
        return new Blob([buffer], { type: "audio/wav" });
    }
    function buildPeaksFromAudioBuffer(audioBuffer, targetBins = 2048) {
        const channelCount = Math.max(1, audioBuffer.numberOfChannels || 1);
        const sampleCount = audioBuffer.length || 0;
        if (!sampleCount) return [0];
        const mono = new Float32Array(sampleCount);
        for (let channelIndex = 0; channelIndex < channelCount; channelIndex += 1) {
            const channelData = audioBuffer.getChannelData(channelIndex);
            for (let index = 0; index < sampleCount; index += 1) {
                mono[index] += Math.abs(channelData[index]) / channelCount;
            }
        }
        if (mono.length <= targetBins) return Array.from(mono, (value) => clamp(value, 0, 1));
        const peaks = [];
        const samplesPerBin = Math.max(1, Math.ceil(mono.length / targetBins));
        for (let offset = 0; offset < mono.length; offset += samplesPerBin) {
            let peak = 0;
            const end = Math.min(mono.length, offset + samplesPerBin);
            for (let index = offset; index < end; index += 1) {
                if (mono[index] > peak) peak = mono[index];
            }
            peaks.push(clamp(peak, 0, 1));
        }
        return peaks;
    }
    async function previewRecording(blob, filename, decoded = null) {
        clearRecordingObjectUrl();
        const objectUrl = URL.createObjectURL(blob);
        state.recordingObjectUrl = objectUrl;
        state.mediaType = "audio";
        state.filename = filename;
        state.status = L.processingRecording;
        state.mediaReady = true;
        audioEl.src = objectUrl;
        audioEl.load();
        videoEl.removeAttribute("src");
        videoEl.load();
        try {
            const decodedBuffer = decoded || await decodeAudioBlob(blob);
            state.duration = Number(decodedBuffer.duration || 0);
            state.sampleRate = Number(decodedBuffer.sampleRate || 0);
            state.channels = Number(decodedBuffer.numberOfChannels || 0);
            state.peaks = buildPeaksFromAudioBuffer(decodedBuffer);
            state.status = L.dragHint;
            state.cropStart = 0;
            state.cropEnd = -1;
            state.zoom = MIN_ZOOM;
            state.viewStartSeconds = 0;
            persistViewport();
            updateZoomControls();
            updateScrollbar();
            updateText();
            drawWaveform();
        } catch {
            state.status = L.recordingSaved;
            updateText();
        }
    }
    async function stopRecording() {
        if (!mediaRecorder) return;
        const recorder = mediaRecorder;
        mediaRecorder = null;
        state.isRecording = false;
        updateText();
        await new Promise((resolve) => { recorder.addEventListener("stop", resolve, { once: true }); recorder.stop(); });
        if (mediaStream) { mediaStream.getTracks().forEach((track) => track.stop()); mediaStream = null; }
    }
    async function uploadRecording(blob, filename) {
        const form = new FormData();
        form.append("audio", blob, filename);
        const response = await api.fetchApi(`${ROUTE_BASE}/upload_recording`, { method: "POST", body: form });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload?.error || L.recordingUploadFailed);
        return payload?.path || "";
    }
    async function toggleRecording() {
        if (isPreviewNode) return;
        if (state.isRecording) { await stopRecording(); return; }
        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            recordChunks = [];
            mediaRecorder = new MediaRecorder(mediaStream);
            const recordingMimeType = mediaRecorder.mimeType || "audio/webm";
            mediaRecorder.addEventListener("dataavailable", (event) => { if (event.data?.size) recordChunks.push(event.data); });
            mediaRecorder.addEventListener("stop", async () => {
                try {
                    const blob = new Blob(recordChunks, { type: recordingMimeType });
                    let uploadBlob = blob;
                    let decodedBuffer = null;
                    try {
                        decodedBuffer = await decodeAudioBlob(blob);
                        uploadBlob = audioBufferToWavBlob(decodedBuffer);
                    } catch {}
                    await previewRecording(uploadBlob, L.micRecordingName, decodedBuffer);
                    const savedPath = await uploadRecording(uploadBlob, "recording.wav");
                    if (savedPath) {
                        state.mode = "record";
                        state.sourcePath = savedPath;
                        state.recordedPath = savedPath;
                        state.cropStart = 0;
                        state.cropEnd = -1;
                        syncWidgets();
                        await fetchMetadata(savedPath);
                    }
                } catch (error) {
                    state.status = error?.message || L.recordingSaveFailed;
                    updateText();
                }
            });
            mediaRecorder.start();
            state.isRecording = true;
            state.status = L.recording;
            updateText();
        } catch (error) {
            state.isRecording = false;
            state.status = error?.message || L.micDenied;
            updateText();
        }
    }
    function seekTo(seconds) {
        const media = getActiveMedia();
        if (!media || !state.mediaReady || state.duration <= 0) return;
        media.currentTime = clamp(seconds, 0, state.duration);
        drawWaveform();
    }
    async function togglePlay() {
        const media = getActiveMedia();
        if (!media || !state.mediaReady || !media.src) return;
        const bounds = getSelectionBounds();
        if (isAnyMediaPlaying()) {
            pauseAllMedia();
        } else {
            if (media.currentTime < bounds.left || media.currentTime > bounds.right) media.currentTime = bounds.left;
            try { await media.play(); scheduleDrawLoop(); } catch { state.status = L.autoplayBlocked; }
        }
        updateText();
    }
    function toggleLoop() {
        state.isLooping = !state.isLooping;
        syncWidgets();
        updateText();
    }
    /**
     * Курсор — в начало лупа, то есть к левой границе выделения.
     *
     * Без выделения левая граница равна нулю, и кнопка отматывает к началу
     * файла — ровно то, чего от неё ждут. Воспроизведение не трогается: идёт
     * звук — он продолжится с новой точки, стоит — курсор просто переедет.
     */
    function toLoopStart() {
        seekTo(getSelectionBounds().left);
        updateText();
    }
    function updateSelectionFromSeconds(left, right) {
        const duration = Math.max(0, state.duration);
        if (duration <= 0) return;
        const clampedLeft = clamp(left, 0, duration);
        const clampedRight = clamp(right, clampedLeft, duration);
        state.cropStart = clampedLeft;
        state.cropEnd = clampedRight >= duration - 0.01 ? -1 : clampedRight;
        syncWidgets();
        drawWaveform();
    }
    function canvasSecondsFromPointer(event) {
        const rect = canvas.getBoundingClientRect();
        const x = clamp(event.clientX - rect.left, 0, rect.width);
        return xToSeconds(x, rect.width);
    }
    function hitTestHandle(pointerSeconds) {
        const rect = canvas.getBoundingClientRect();
        const viewSeconds = getViewSeconds();
        const secondsPerPixel = rect.width > 0 ? viewSeconds / rect.width : viewSeconds;
        const hitSeconds = HANDLE_HITBOX * secondsPerPixel;
        const viewStart = state.viewStartSeconds;
        const viewEnd = viewStart + viewSeconds;
        const bounds = getSelectionBounds();
        const leftInView = bounds.left >= viewStart - hitSeconds && bounds.left <= viewEnd + hitSeconds;
        const rightInView = bounds.right >= viewStart - hitSeconds && bounds.right <= viewEnd + hitSeconds;
        if (leftInView && Math.abs(pointerSeconds - bounds.left) <= hitSeconds) return "left";
        if (rightInView && Math.abs(pointerSeconds - bounds.right) <= hitSeconds) return "right";
        return null;
    }
    function onCanvasPointerDown(event) {
        if (state.duration <= 0) return;
        const pointerSeconds = canvasSecondsFromPointer(event);
        const handle = hitTestHandle(pointerSeconds);
        const bounds = getSelectionBounds();
        state.dragMode = handle === "left" || handle === "right" ? handle : "pending-range";
        state.dragAnchorSeconds = pointerSeconds;
        state.dragStartLeft = bounds.left;
        state.dragStartRight = bounds.right;
        updateCanvasCursor(pointerSeconds);
        canvas.setPointerCapture?.(event.pointerId);
    }
    function onCanvasPointerMove(event) {
        const pointerSeconds = canvasSecondsFromPointer(event);
        if (!state.dragMode || state.duration <= 0) {
            updateCanvasCursor(pointerSeconds);
            return;
        }
        if (state.dragMode === "left") { updateSelectionFromSeconds(pointerSeconds, getSelectionBounds().right); return; }
        if (state.dragMode === "right") { updateSelectionFromSeconds(getSelectionBounds().left, pointerSeconds); return; }
        if (state.dragMode === "pending-range") {
            const widthPx = Math.max(80, canvas.clientWidth || 80);
            const minDragSeconds = getViewSeconds() / widthPx;
            if (Math.abs(pointerSeconds - state.dragAnchorSeconds) >= minDragSeconds) state.dragMode = "range";
            else return;
        }
        if (state.dragMode === "range") updateSelectionFromSeconds(Math.min(state.dragAnchorSeconds, pointerSeconds), Math.max(state.dragAnchorSeconds, pointerSeconds));
    }
    function onCanvasPointerUp(event) {
        if (!state.dragMode) return;
        const pointerSeconds = canvasSecondsFromPointer(event);
        if (state.dragMode === "pending-range") seekTo(pointerSeconds);
        else if (state.dragMode === "range") updateSelectionFromSeconds(Math.min(state.dragAnchorSeconds, pointerSeconds), Math.max(state.dragAnchorSeconds, pointerSeconds));
        state.dragMode = null;
        updateCanvasCursor(pointerSeconds);
        canvas.releasePointerCapture?.(event.pointerId);
    }
    function resetCrop() { state.cropStart = 0; state.cropEnd = -1; syncWidgets(); drawWaveform(); }

    function onCanvasWheel(event) {
        // Cmd counts as well as Ctrl. On a Mac ctrl+wheel is taken by the
        // system's own screen zoom, so a Ctrl-only check left this control
        // unreachable there — and every other surface in the pack already
        // treats the two as one modifier.
        if (event.target !== canvas || (!event.ctrlKey && !event.metaKey)) return;
        if (state.duration <= 0) return;
        event.preventDefault();
        event.stopPropagation();
        const anchorSeconds = canvasSecondsFromPointer(event);
        const factor = event.deltaY < 0 ? WHEEL_ZOOM_STEP : 1 / WHEEL_ZOOM_STEP;
        setZoom(state.zoom * factor, anchorSeconds);
    }
    function zoomFromButton(direction) {
        if (state.duration <= 0) return;
        const factor = direction > 0 ? ZOOM_STEP : 1 / ZOOM_STEP;
        const centerSeconds = state.viewStartSeconds + getViewSeconds() / 2;
        setZoom(state.zoom * factor, centerSeconds);
    }
    let scrollDrag = null;
    function onScrollbarThumbPointerDown(event) {
        if (state.duration <= 0 || state.zoom <= MIN_ZOOM + 1e-3) return;
        event.preventDefault();
        event.stopPropagation();
        const trackRect = scrollbar.getBoundingClientRect();
        const thumbRect = scrollbarThumb.getBoundingClientRect();
        scrollDrag = {
            pointerId: event.pointerId,
            offsetX: event.clientX - thumbRect.left,
            trackLeft: trackRect.left,
            trackWidth: trackRect.width,
        };
        scrollbarThumb.setPointerCapture?.(event.pointerId);
    }
    function onScrollbarThumbPointerMove(event) {
        if (!scrollDrag || event.pointerId !== scrollDrag.pointerId) return;
        const viewSeconds = getViewSeconds();
        if (viewSeconds <= 0 || viewSeconds >= state.duration) return;
        const thumbWidth = clamp(scrollDrag.trackWidth / Math.max(MIN_ZOOM, state.zoom), SCROLL_THUMB_MIN_PX, scrollDrag.trackWidth);
        const maxThumbLeft = Math.max(0, scrollDrag.trackWidth - thumbWidth);
        if (maxThumbLeft <= 0) return;
        const nextThumbLeft = clamp(event.clientX - scrollDrag.trackLeft - scrollDrag.offsetX, 0, maxThumbLeft);
        const maxStart = Math.max(0, state.duration - viewSeconds);
        setViewStart((nextThumbLeft / maxThumbLeft) * maxStart);
    }
    function onScrollbarThumbPointerUp(event) {
        if (!scrollDrag || event.pointerId !== scrollDrag.pointerId) return;
        scrollbarThumb.releasePointerCapture?.(event.pointerId);
        scrollDrag = null;
    }
    function onScrollbarTrackPointerDown(event) {
        if (event.target === scrollbarThumb) return;
        if (state.duration <= 0 || state.zoom <= MIN_ZOOM + 1e-3) return;
        event.preventDefault();
        event.stopPropagation();
        const trackRect = scrollbar.getBoundingClientRect();
        const viewSeconds = getViewSeconds();
        const thumbWidth = clamp(trackRect.width / Math.max(MIN_ZOOM, state.zoom), SCROLL_THUMB_MIN_PX, trackRect.width);
        const maxThumbLeft = Math.max(0, trackRect.width - thumbWidth);
        if (maxThumbLeft <= 0) return;
        const clickX = clamp(event.clientX - trackRect.left, 0, trackRect.width);
        // Center thumb on click point.
        const targetThumbLeft = clamp(clickX - thumbWidth / 2, 0, maxThumbLeft);
        const maxStart = Math.max(0, state.duration - viewSeconds);
        setViewStart((targetThumbLeft / maxThumbLeft) * maxStart);
    }

    // Vue forwards wheel events to the graph before they reach the waveform.
    // Capture only while the pointer is over this track.
    const bindWaveWheel = () => document.addEventListener("wheel", onCanvasWheel, { capture: true, passive: false });
    const unbindWaveWheel = () => document.removeEventListener("wheel", onCanvasWheel, true);
    canvas.addEventListener("pointerenter", bindWaveWheel);
    canvas.addEventListener("pointerleave", unbindWaveWheel);
    canvas.addEventListener("pointerdown", onCanvasPointerDown);
    canvas.addEventListener("pointermove", onCanvasPointerMove);
    canvas.addEventListener("pointerup", onCanvasPointerUp);
    canvas.addEventListener("pointerleave", () => {
        if (!state.dragMode) updateCanvasCursor(null);
    });
    canvas.addEventListener("dblclick", () => resetCrop());
    if (loadButton && fileInput) {
        loadButton.addEventListener("click", () => { fileInput.click(); });
    }
    if (recordButton) {
        recordButton.addEventListener("click", async () => { await toggleRecording(); });
    }
    resetCropButton.addEventListener("click", () => resetCrop());
    zoomInButton.addEventListener("click", () => zoomFromButton(+1));
    zoomOutButton.addEventListener("click", () => zoomFromButton(-1));
    zoomFitButton.addEventListener("click", () => resetViewport());
    scrollbarThumb.addEventListener("pointerdown", onScrollbarThumbPointerDown);
    scrollbarThumb.addEventListener("pointermove", onScrollbarThumbPointerMove);
    scrollbarThumb.addEventListener("pointerup", onScrollbarThumbPointerUp);
    scrollbarThumb.addEventListener("pointercancel", onScrollbarThumbPointerUp);
    scrollbar.addEventListener("pointerdown", onScrollbarTrackPointerDown);
    toLoopStartButton.addEventListener("click", () => { toLoopStart(); });
    playButton.addEventListener("click", async () => { await togglePlay(); });
    loopButton.addEventListener("click", () => { toggleLoop(); });
    if (fileInput) {
        fileInput.addEventListener("change", async () => {
            const [selectedFile] = Array.from(fileInput.files || []);
            await chooseSourceFile(selectedFile);
        });
    }
    [audioEl, videoEl].forEach((media) => {
        media.addEventListener("timeupdate", () => {
            const bounds = getSelectionBounds();
            if (bounds.right > bounds.left && media.currentTime >= bounds.right) {
                if (state.isLooping) {
                    media.currentTime = bounds.left;
                    if (media.paused) {
                        media.play().catch(() => {});
                    }
                } else {
                    media.pause();
                    media.currentTime = bounds.right;
                }
            }
            drawWaveform();
        });
        media.addEventListener("play", () => { scheduleDrawLoop(); updateText(); });
        media.addEventListener("pause", () => { updateText(); drawWaveform(); });
        media.addEventListener("loadedmetadata", () => drawWaveform());
        media.addEventListener("ended", () => {
            const bounds = getSelectionBounds();
            if (!state.isLooping) {
                updateText();
                drawWaveform();
                return;
            }
            media.currentTime = bounds.left;
            media.play().catch(() => {});
        });
        media.addEventListener("error", () => { state.status = L.codecUnavailable; updateText(); });
    });
    const previousOnResize = node.onResize;
    node.onResize = function onResize() {
        const result = previousOnResize?.apply(this, arguments);
        syncDomSize();
        updateScrollbar();
        drawWaveform();
        return result;
    };
    const resizeObserver = new ResizeObserver(() => { updateScrollbar(); drawWaveform(); });
    resizeObserver.observe(container);
    // ⚠️ Раньше здесь стоял опрос раз в 300 мс — вечный таймер на каждую ноду.
    // Теперь значение само сообщает о смене (см. watchSourceWidget ниже), а эта
    // функция осталась тем, чем была: реакцией на смену пути.
    const onSourceChanged = () => {
        const nextSourcePath = normalizeSourcePathValue(getWidgetValue(node, INPUT_SOURCE_PATH, ""));
        if (nextSourcePath === state.sourcePath) return;
        // Восстановление графа: только запоминаем путь. Режим и остальное
        // виджеты доводит rehydrate из сохранённых значений — иначе сброс здесь
        // затрёт восстановленный mode (см. флаг у объявления state).
        if (restoringWorkflow) { state.sourcePath = nextSourcePath; return; }
        if (!nextSourcePath && state.mode === "record" && state.recordedPath) return;
        if (!nextSourcePath && state.sourcePath) return;
        const isSwap = Boolean(state.sourcePath) && Boolean(nextSourcePath) && nextSourcePath !== state.sourcePath;
        state.sourcePath = nextSourcePath;
        state.mode = "load";
        state.recordedPath = "";
        if (isSwap) {
            state.cropStart = 0;
            state.cropEnd = -1;
        }
        syncWidgets();
        fetchMetadata(state.sourcePath);
    };

    /**
     * Следить за значением виджета, не опрашивая его.
     *
     * ⚠️ Слушать только `callback` нельзя: интерфейс зовёт его не всегда —
     * замерено на TS Video Guide, где адрес, вставленный человеком, до ноды не
     * доходил вовсе. Поэтому перехватывается само присваивание.
     */
    const watchSourceWidget = () => {
        if (isPreviewNode) return () => {};
        const widget = getWidget(node, INPUT_SOURCE_PATH);
        if (!widget) return () => {};
        let stored = widget.value;
        try {
            Object.defineProperty(widget, "value", {
                configurable: true,
                enumerable: true,
                get: () => stored,
                set(next) {
                    const changed = next !== stored;
                    stored = next;
                    if (changed) onSourceChanged();
                },
            });
        } catch (error) {
            console.warn("[TS AudioLoader] could not watch the source widget", error);
            return () => {};
        }
        return () => {
            try {
                delete widget.value;
                widget.value = stored;
            } catch { /* виджет уже унесли вместе с нодой */ }
        };
    };
    const unwatchSourceWidget = watchSourceWidget();
    // ⚠️ Звук дешевле картинки, но у этой ноды есть и ВИДЕО-элемент (файл со
    // звуковой дорожкой открывается как видео), а он декодируется видеокартой —
    // той же, на которой считает ComfyUI. Сторож снимает воспроизведение на
    // время прогона и когда ноду не видно.
    const unguardAudio = guardPlayback({ media: audioEl, watch: container });
    const unguardVideo = guardPlayback({ media: videoEl, watch: container });

    node._tsAudioLoaderCleanup = () => {
        disposed = true;
        unbindWaveWheel();
        fullscreen?.close();
        ++metadataRequest;
        resizeObserver.disconnect();
        unwatchSourceWidget();
        if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = 0; }
        clearRecordingObjectUrl();
        [audioEl, videoEl].forEach((media) => { media.pause(); media.removeAttribute("src"); media.load(); });
        if (mediaRecorder && state.isRecording) { try { mediaRecorder.stop(); } catch {} }
        if (mediaStream) { mediaStream.getTracks().forEach((track) => track.stop()); mediaStream = null; }
        unguardAudio();
        unguardVideo();
    };

    // Without this hook a deleted node leaks its poll interval, RAF loop,
    // ResizeObserver, object URLs and — worst — the live microphone stream.
    // The original onRemoved is captured once so repeated setup calls don't
    // stack wrappers; the wrapper always calls the *current* cleanup.
    if (!node._tsAudioLoaderOriginalOnRemoved) {
        node._tsAudioLoaderOriginalOnRemoved = node.onRemoved;
        node.onRemoved = function onRemovedWithAudioCleanup() {
            try { node._tsAudioLoaderCleanup?.(); } catch { /* already torn down */ }
            return node._tsAudioLoaderOriginalOnRemoved?.apply(this, arguments);
        };
    }
    node._tsAudioLoaderApplyPayload = (payload, persist = true) => {
        if (!payload || disposed) return;
        ++metadataRequest;
        state.isLoading = false;
        applyMediaPayload(payload, { persist });
    };
    node._tsAudioLoaderRehydrate = () => {
        refreshSwatch?.();
        if (!isPreviewNode) {
            const restoredMode = String(getWidgetValue(node, INPUT_MODE, state.mode) || state.mode || "load");
            const restoredSource = normalizeSourcePathValue(getWidgetValue(node, INPUT_SOURCE_PATH, state.sourcePath));
            state.mode = restoredMode;
            state.sourcePath = restoredSource;
            // Граф мог прийти со старым написанием пути (обратные косые) — оно
            // и подсвечивало ноду красным. Чиним значение до того, как за него
            // возьмётся сканер недостающих медиа: он идёт после загрузки графа,
            // а этот хук — внутри неё.
            if (restoredSource !== getWidgetValue(node, INPUT_SOURCE_PATH, "")) {
                setWidgetValue(node, INPUT_SOURCE_PATH, restoredSource);
            }
            rememberSourceOption(node, restoredSource);
        }
        // Значения из графа восстановлены — дальше onSourceChanged работает
        // как при живом взаимодействии (см. флаг у объявления state).
        restoringWorkflow = false;
        const restoredCropStart = readPersistedNumber(node, INPUT_CROP_START, state.cropStart);
        const restoredCropEnd = readPersistedNumber(node, INPUT_CROP_END, state.cropEnd);
        state.cropStart = restoredCropStart;
        state.cropEnd = restoredCropEnd;
        if (node.properties && Object.prototype.hasOwnProperty.call(node.properties, "ts_audio_loader_loop")) {
            state.isLooping = Boolean(node.properties.ts_audio_loader_loop);
        }
        const restoredZoom = Number(node.properties?.[PROP_ZOOM]);
        if (Number.isFinite(restoredZoom)) {
            state.zoom = clamp(restoredZoom, MIN_ZOOM, MAX_ZOOM);
        }
        const restoredViewStart = Number(node.properties?.[PROP_VIEW_START]);
        if (Number.isFinite(restoredViewStart)) {
            state.viewStartSeconds = Math.max(0, restoredViewStart);
        }
        clampViewStart();
        updateZoomControls();
        updateScrollbar();
        if (isPreviewNode) {
            restorePreviewState();
        } else if (state.sourcePath) {
            fetchMetadata(state.sourcePath);
        } else {
            updateText();
            drawWaveform();
        }
    };
    if (!isPreviewNode) addFileStemWidget(node);
    requestAnimationFrame(() => {
        // Свеже брошенная нода (без загрузки графа) не получает rehydrate —
        // снимаем флаг здесь, к первому кадру миграция и configure уже позади.
        restoringWorkflow = false;
        syncDomSize();
        updateZoomControls();
        updateScrollbar();
        updateText();
        drawWaveform();
        if (isPreviewNode) {
            restorePreviewState();
        } else if (state.sourcePath) {
            fetchMetadata(state.sourcePath);
        }
    });
}

