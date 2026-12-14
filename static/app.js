"use strict";
const $ = (selector) => document.querySelector(selector);
let samples = [],
  uploaded,
  current,
  neuralInstalled,
  mode = "baseline",
  request;
const question = $("#question");

async function api(path, data) {
  const response = await fetch(
    path,
    data ? { method: "POST", body: data } : {},
  );
  const json = await response.json();
  if (!response.ok)
    throw Error(
      typeof json.detail === "string"
        ? json.detail
        : "Check the PDF and question.",
    );
  return json;
}

function showGuide(setup) {
  $("#guide-title").textContent = setup ? "Set up Neural RAG" : "How it works";
  $("#setup").hidden = !setup;
  $("#explain").hidden = setup;
  $("#guide").showModal();
}

function clearResult() {
  request = null;
  $("#ask").disabled = false;
  $("#status").textContent = "";
  $("#result").hidden = true;
}

function renderList() {
  const docs = uploaded ? [uploaded, ...samples] : samples;
  $("#count").textContent = docs.length;
  $("#list").replaceChildren();
  for (const doc of docs) {
    const button = $("#item").content.firstElementChild.cloneNode(true);
    button.querySelector("strong").textContent = doc.name;
    button.querySelector("small").textContent =
      doc.role + " · " + doc.pages + (doc.pages === 1 ? " page" : " pages");
    button.setAttribute("aria-pressed", doc === current);
    button.onclick = () => select(doc);
    $("#list").append(button);
  }
}

function select(doc) {
  current = doc;
  clearResult();
  $("#view").href = doc.url;
  $("#upload-status").textContent = doc.warning || "";
  for (const [i, button] of [...$("#list").children].entries()) {
    const selected = (uploaded ? [uploaded, ...samples] : samples)[i] === doc;
    button.setAttribute("aria-pressed", selected);
    if (selected)
      button.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  if (question.value.trim()) ask();
}

async function ask() {
  if (!current || !question.value.trim()) {
    question.focus();
    return;
  }
  const id = Symbol();
  request = id;
  $("#ask").disabled = true;
  $("#result").hidden = true;
  $("#status").textContent =
    mode === "neural"
      ? "Searching with MiniLM and FLAN-T5. The first run can take a few minutes to download the models."
      : "Searching the selected notice…";
  const data = new FormData();
  data.set("question", question.value);
  data.set("mode", mode);
  if (current.file) data.set("pdf", current.file);
  else data.set("sample", current.name);
  try {
    const result = await api("/api/ask", data);
    if (id !== request) return;
    $("#status").textContent = "";
    $("#copy span").textContent = "Copy";
    $("#label").textContent = result.page ? "Answer" : "No matching passage";
    $("#answer").textContent = result.answer;
    $("#source").hidden = !result.page;
    $("#cite").href = current.url + "#page=" + result.page;
    $("#cite span").textContent = result.file + " · p. " + result.page;
    $("blockquote").textContent = "“" + result.evidence + "”";
    $("#method").textContent = result.page
      ? (mode === "neural" ? "MiniLM + FAISS" : "TF-IDF") +
        "  ·  " +
        result.method
      : "Try different wording or open " +
        result.file +
        " to check it directly.";
    $("#copy").onclick = async () => {
      const citation = result.page
        ? "\n" + result.file + ", page " + result.page + "\n" + result.evidence
        : "";
      try {
        await navigator.clipboard.writeText(result.answer + citation);
        $("#copy span").textContent = "Copied";
      } catch {
        $("#copy span").textContent = "Select text to copy";
      }
    };
    $("#result").hidden = false;
  } catch (error) {
    if (id === request) $("#status").textContent = error.message;
  } finally {
    if (id === request) $("#ask").disabled = false;
  }
}

$("#form").onsubmit = (event) => {
  event.preventDefault();
  ask();
};
question.oninput = clearResult;
for (const chip of document.querySelectorAll("[data-q]")) {
  chip.onclick = () => {
    question.value = chip.dataset.q;
    ask();
  };
}
$("#help").onclick = () => showGuide(false);
$("#dismiss").onclick = () => $("#guide").close();
for (const id of ["baseline", "neural"]) {
  $("#" + id).onclick = () => {
    if (id === mode) return;
    if (id === "neural" && !neuralInstalled) return showGuide(true);
    mode = id;
    $("#baseline").setAttribute("aria-pressed", mode === "baseline");
    $("#neural").setAttribute("aria-pressed", mode === "neural");
    clearResult();
    if (question.value.trim()) ask();
  };
}
$("#add").onclick = () => $("#file").click();
$("#file").onchange = async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  const status = $("#upload-status");
  if (file.size > 5 * 1024 * 1024) {
    status.textContent = "Choose a PDF of 5 MB or less.";
    return;
  }
  status.textContent = "Reading PDF…";
  $("#add").disabled = true;
  const data = new FormData();
  data.set("pdf", file);
  try {
    const meta = await api("/api/inspect", data);
    if (uploaded) URL.revokeObjectURL(uploaded.url);
    uploaded = {
      name: file.name,
      role: "Your file",
      pages: meta.pages,
      file,
      url: URL.createObjectURL(file),
      warning: meta.blank_pages.length
        ? "No text on pages " + meta.blank_pages.join(", ") + ". Try OCR."
        : "",
    };
    renderList();
    select(uploaded);
  } catch (error) {
    status.textContent = error.message;
  } finally {
    $("#add").disabled = false;
  }
};
api("/api/notices")
  .then((data) => {
    samples = data.samples.map((doc) => ({
      ...doc,
      url: "/samples/" + encodeURIComponent(doc.name),
    }));
    neuralInstalled = data.neural;
    renderList();
    select(samples[0]);
  })
  .catch(() => {
    $("#status").textContent =
      "Could not load sample PDFs. Restart the local app and refresh.";
  });
