const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

async function parseErrorMessage(response) {
  try {
    const payload = await response.json();
    if (typeof payload.detail === "string") return payload.detail;
    if (Array.isArray(payload.detail)) {
      return payload.detail
        .map((item) => (typeof item === "string" ? item : item.msg || JSON.stringify(item)))
        .join("; ");
    }
    return `Request failed with status ${response.status}`;
  } catch {
    return `Request failed with status ${response.status}`;
  }
}

export async function getHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  if (!response.ok) throw new Error(await parseErrorMessage(response));
  return response.json();
}

export async function getMetadata() {
  const response = await fetch(`${API_BASE_URL}/api/metadata`);
  if (!response.ok) throw new Error(await parseErrorMessage(response));
  return response.json();
}

export async function getMetrics() {
  const response = await fetch(`${API_BASE_URL}/api/metrics`);
  if (!response.ok) throw new Error(await parseErrorMessage(response));
  return response.json();
}

export async function predictStudent(mode, student) {
  const response = await fetch(`${API_BASE_URL}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, student }),
  });
  if (!response.ok) throw new Error(await parseErrorMessage(response));
  return response.json();
}

export async function predictBatchCsv(mode, file) {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(
    `${API_BASE_URL}/api/predict/batch?mode=${encodeURIComponent(mode)}`,
    {
      method: "POST",
      body: formData,
    }
  );
  if (!response.ok) throw new Error(await parseErrorMessage(response));
  return response.json();
}

export { API_BASE_URL };
