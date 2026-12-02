/* Clean Fetch API Wrapper for Flask Backend */

window.API = {
  async get(url) {
    const res = await fetch(url);
    if (!res.ok) {
      const msg = await res.text();
      throw new Error(`GET ${url} failed (${res.status}): ${msg}`);
    }
    return res.json();
  },

  async post(url, body = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const msg = await res.text();
      throw new Error(`POST ${url} failed (${res.status}): ${msg}`);
    }
    return res.json();
  },

  async upload(url, formData) {
    const res = await fetch(url, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `Upload failed (${res.status})`);
    }
    return data;
  },
};
