"use strict";

const management = document.querySelector("#catalog-management");
const progress = document.querySelector("#catalog-progress");
const errorMessage = document.querySelector("#catalog-error");
const buttons = management.querySelectorAll('button[type="submit"]');
const flashKey = "catalog-management-feedback";

progress.textContent = sessionStorage.getItem(flashKey) || "";
sessionStorage.removeItem(flashKey);

function enableButtons(enabled) {
  for (const button of buttons) button.disabled = !enabled;
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function redirect(message, catalogId) {
  const link = new URL(management.dataset.page, location.href);
  link.searchParams.set("method", management.dataset.method);
  if (catalogId) link.searchParams.set("catalog", catalogId);
  sessionStorage.setItem(flashKey, message);
  location.assign(link);
}

async function submit(endpoint, contentType, body, pendingMessage, onSuccess) {
  enableButtons(false);
  progress.textContent = pendingMessage;
  errorMessage.hidden = true;
  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: {"Content-Type": contentType, "X-CSRF-Token": management.dataset.csrf},
      body,
      mode: "same-origin",
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || "Операція не вдалася. Спробуйте ще раз.");
    }
    onSuccess(response.status === 204 ? null : await response.json());
  } catch (error) {
    progress.textContent = "";
    showError(error.message);
    enableButtons(true);
  }
}

document.querySelector("#create-catalog")?.addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  submit(form.dataset.endpoint, "application/json", JSON.stringify({name: form.elements.name.value}),
    "Створення каталогу…", (result) => redirect("Каталог створено.", result.catalog.id));
});

document.querySelector("#import-catalog")?.addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const file = form.elements.file.files[0];
  const format = file.name.split(".").pop().toLowerCase();
  if (!file.name.includes(".") || !["csv", "json"].includes(format)) {
    showError("Виберіть файл .csv або .json.");
    return;
  }
  const url = new URL(form.dataset.endpoint, location.href);
  url.search = new URLSearchParams({
    revision: form.dataset.revision,
    default_source: form.elements.default_source.value,
    replace_existing: form.elements.replace_existing.checked,
  });
  submit(url, format === "csv" ? "text/csv" : "application/json", file, "Імпорт та індексація…",
    (result) => redirect(`Додано: ${result.added}. Оновлено: ${result.updated}. Дублікатів: ${result.duplicates}.`,
      form.dataset.catalog));
});

document.querySelector("#delete-catalog")?.addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  if (!window.confirm("Видалити каталог і всі його пропозиції?")) return;
  submit(form.dataset.endpoint, "application/json", JSON.stringify({revision: Number(form.dataset.revision)}),
    "Видалення каталогу…", () => redirect("Каталог видалено."));
});

enableButtons(true);
