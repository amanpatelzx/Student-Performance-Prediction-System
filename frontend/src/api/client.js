const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const TOKEN_STORAGE_KEY = "spp_auth_token";

export function getStoredToken() {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

export function setStoredToken(token) {
  try {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } catch {
    // Ignore storage quota / privacy mode failures
  }
}

export function clearStoredToken() {
  try {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // Ignore storage failures
  }
}

function authHeaders(extra = {}) {
  const token = getStoredToken();
  return token
    ? { ...extra, Authorization: `Bearer ${token}` }
    : { ...extra };
}

async function parseErrorMessage(response) {
  try {
    const payload = await response.json();
    if (typeof payload.detail === "string") return payload.detail;
    if (Array.isArray(payload.detail)) {
      return payload.detail
        .map((item) =>
          typeof item === "string" ? item : item.msg || JSON.stringify(item)
        )
        .join("; ");
    }
    return `Request failed with status ${response.status}`;
  } catch {
    return `Request failed with status ${response.status}`;
  }
}

async function makeApiError(response) {
  const message = await parseErrorMessage(response);
  const err = new Error(message);
  err.status = response.status;
  return err;
}

export async function getHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export async function getMetadata() {
  const response = await fetch(`${API_BASE_URL}/api/metadata`);
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export async function getMetrics() {
  const response = await fetch(`${API_BASE_URL}/api/metrics`);
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export async function registerUser({ name, email, password }) {
  const response = await fetch(`${API_BASE_URL}/api/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, email, password }),
  });
  if (!response.ok) throw await makeApiError(response);
  const data = await response.json();
  setStoredToken(data.access_token);
  return data;
}

export async function loginUser({ email, password }) {
  const response = await fetch(`${API_BASE_URL}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!response.ok) throw await makeApiError(response);
  const data = await response.json();
  setStoredToken(data.access_token);
  return data;
}

export async function getCurrentUser() {
  const response = await fetch(`${API_BASE_URL}/api/auth/me`, {
    headers: authHeaders(),
  });
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export async function predictStudent(mode, student) {
  const response = await fetch(`${API_BASE_URL}/api/predict`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ mode, student }),
  });
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export async function predictBatchCsv(mode, file) {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(
    `${API_BASE_URL}/api/predict/batch?mode=${encodeURIComponent(mode)}`,
    {
      method: "POST",
      headers: authHeaders(),
      body: formData,
    }
  );
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export async function getPredictionHistory() {
  const response = await fetch(`${API_BASE_URL}/api/history/predictions`, {
    headers: authHeaders(),
  });
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export async function deletePredictionHistory(recordId) {
  const response = await fetch(
    `${API_BASE_URL}/api/history/predictions/${encodeURIComponent(recordId)}`,
    {
      method: "DELETE",
      headers: authHeaders(),
    }
  );
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export async function getBatchHistory() {
  const response = await fetch(`${API_BASE_URL}/api/history/batches`, {
    headers: authHeaders(),
  });
  if (!response.ok) throw await makeApiError(response);
  return response.json();
}

export { API_BASE_URL };
