import { excluded, loadLookup } from "./lookup.js";

export async function enableHighlights(paper) {
  const { paragraphs, lookup } = await loadLookup(paper);
  // The first paragraph can be a result, but has no earlier context of its own.
  const selectable = paragraphs.slice(1);
  for (const p of selectable) p.classList.add("dynamikoa-selectable");

  const track = document.querySelector("#highlight-track");
  const [contextMark, selectionMark] = track.children;
  let dragging;
  let origin;
  let passage;
  let earlier;

  function positionMarks() {
    if (!earlier) return;
    // The native scrollbar spans the entire viewport, including the header.
    const scale = innerHeight / document.scrollingElement.scrollHeight;
    const position = target => {
      const rect = target.getBoundingClientRect();
      return (scrollY + rect.top + rect.height / 2) * scale;
    };
    const upper = position(earlier);
    const lower = position(passage);
    contextMark.style.top = `${upper}px`;
    selectionMark.style.top = `${lower}px`;
    track.style.setProperty("--half-gap", `${(lower - upper) / 2}px`);
  }

  function paragraphAt(node) {
    if (!paper.contains(node)) return;
    const element = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
    if (!element.closest(excluded)) return selectable.find(p => p.contains(node));
  }

  function clearResult() {
    earlier?.classList.remove("dynamikoa-context");
    origin?.classList.remove("dynamikoa-origin");
    earlier = null;
    origin = null;
    passage = null;
    track.hidden = true;
  }

  // Limit native selection before Chrome paints the first frame of a drag.
  paper.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0 || event.target.closest(excluded)) return;
    const anchor = event.shiftKey && document.getSelection().anchorNode;
    const paragraph = paragraphAt(anchor || event.target) ||
      paragraphAt(document.caretPositionFromPoint?.(event.clientX, event.clientY)?.offsetNode);
    if (!paragraph) return;
    clearResult();
    dragging = true;
    origin = paragraph;
    origin.classList.add("dynamikoa-origin");
    document.body.classList.add("dynamikoa-selecting");
  });

  // Chrome's native triple-click can stop at inline math.
  paper.addEventListener("mousedown", event => {
    if (dragging && event.detail === 3 && event.button === 0) {
      event.preventDefault();
      document.getSelection().selectAllChildren(origin);
    }
  });

  function finishDrag() {
    if (!dragging) return;
    document.body.classList.remove("dynamikoa-selecting");
    dragging = false;
    updateSelection();
  }

  function updateSelection() {
    if (dragging) return;
    clearResult();
    const selection = document.getSelection();
    if (selection.isCollapsed) return;
    const paragraph = paragraphAt(selection.anchorNode);
    // Keyboard and programmatic selections can bypass CSS selection rules.
    if (!paragraph) {
      selection.removeAllRanges();
      return;
    }
    if (!paragraph.contains(selection.focusNode)) {
      const backward = selection.getRangeAt(0).startContainer === selection.focusNode;
      selection.extend(paragraph, backward ? 0 : paragraph.childNodes.length);
    }

    if (!selection.toString().trim()) return;
    origin = paragraph;
    origin.classList.add("dynamikoa-origin");
    passage = selection.getRangeAt(0);
    earlier = lookup(paragraph, passage);
    if (!earlier) return;
    earlier.classList.add("dynamikoa-context");
    track.hidden = false;
    positionMarks();
  }

  function jumpTo(target) {
    const rect = target.getBoundingClientRect();
    const offset = Math.max(90, (innerHeight - rect.height) / 2);
    window.scrollBy({ top: rect.top - offset, behavior: "instant" });
  }

  // Navigating between marks must preserve the native selection.
  track.addEventListener("mousedown", event => event.preventDefault());
  contextMark.onclick = () => jumpTo(earlier);
  selectionMark.onclick = () => jumpTo(passage);
  const observer = new ResizeObserver(positionMarks);
  observer.observe(document.body);
  observer.observe(track);

  window.addEventListener("pointerup", finishDrag, true);
  window.addEventListener("pointercancel", finishDrag, true);
  window.addEventListener("blur", finishDrag);
  document.addEventListener("selectionchange", updateSelection);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && (passage || dragging)) {
      clearResult();
      document.getSelection().removeAllRanges();
    }
  });
}
