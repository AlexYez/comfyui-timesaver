// A textarea's text belongs to the browser. Mirror its layout for a single
// caret hit test, preserving scroll, wrapping and canvas zoom.
const TEXT_LAYOUT = [
    "direction", "fontFamily", "fontSize", "fontWeight", "fontStyle", "fontStretch",
    "letterSpacing", "lineHeight", "overflowWrap", "tabSize",
    "textAlign", "textIndent", "textTransform", "whiteSpace", "wordBreak", "wordSpacing",
    "paddingTop", "paddingRight", "paddingBottom", "paddingLeft",
    "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth",
];

export function textOffsetAtPoint(editor, point) {
    if (!point || !editor.offsetWidth || !editor.offsetHeight) return null;
    const { x, y } = point;
    const doc = editor.ownerDocument;
    const rect = editor.getBoundingClientRect();
    const style = doc.defaultView.getComputedStyle(editor);
    const scaleX = rect.width / editor.offsetWidth;
    const scaleY = rect.height / editor.offsetHeight;
    if (x < rect.left || y < rect.top || y > rect.bottom
        || x > rect.left + (editor.clientWidth + editor.clientLeft) * scaleX) return null;

    const mirror = doc.createElement("div");
    const line = doc.createTextNode(editor.value + "\u200b");
    mirror.append(line);
    for (const property of TEXT_LAYOUT) mirror.style[property] = style[property];
    Object.assign(mirror.style, {
        position: "fixed", left: `${rect.left}px`, top: `${rect.top}px`,
        boxSizing: "border-box", borderStyle: "solid", overflow: "hidden", opacity: "0",
        width: `${editor.clientWidth + editor.clientLeft + parseFloat(style.borderRightWidth)}px`,
        height: `${editor.offsetHeight}px`, transformOrigin: "0 0",
        transform: `scale(${scaleX}, ${scaleY})`, zIndex: "2147483647",
    });
    doc.body.append(mirror);
    try {
        mirror.scrollTop = editor.scrollTop;
        mirror.scrollLeft = editor.scrollLeft;
        const caret = doc.caretPositionFromPoint?.(x, y);
        if (caret?.offsetNode === line) return Math.min(caret.offset, editor.value.length);
        const range = doc.caretRangeFromPoint?.(x, y);
        return range?.startContainer === line ? Math.min(range.startOffset, editor.value.length) : null;
    } finally {
        mirror.remove();
    }
}
