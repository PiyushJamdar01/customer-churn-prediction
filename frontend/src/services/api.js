
/**
 * Customer Churn Prediction - API Service
 *
 * Purpose:
 * Handles communication between the React frontend
 * and FastAPI backend.
 *
 * API operations:
 * 1. Check backend health.
 * 2. Get model information.
 * 3. Predict customer churn.
 * 4. Retrieve prediction history.
 * 5. Upload CSV and train the model.
 */

const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";


// ============================================================
// 1. COMMON API REQUEST FUNCTION
// ============================================================

async function apiRequest(endpoint, options = {}) {
    const response = await fetch(
        `${API_BASE_URL}${endpoint}`,
        options
    );

    const contentType = response.headers.get("content-type") || "";

    const data = contentType.includes("application/json")
        ? await response.json()
        : await response.text();

    if (!response.ok) {
        const detail =
            typeof data === "object" && data !== null
                ? data.detail
                : data;

        const message =
            typeof detail === "string"
                ? detail
                : JSON.stringify(detail || `Request failed: ${response.status}`);

        throw new Error(message);
    }

    return data;
}


// ============================================================
// 2. CHECK API HEALTH
// ============================================================

export async function getHealth() {
    return apiRequest("/health");
}


// ============================================================
// 3. GET MODEL INFORMATION
// ============================================================

export async function getModelInfo() {
    return apiRequest("/model/info");
}


// ============================================================
// 4. PREDICT CUSTOMER CHURN
// ============================================================

export async function predictCustomer(customerData) {
    return apiRequest("/predict", {
        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify(customerData)
    });
}


// ============================================================
// 5. GET PREDICTION HISTORY
// ============================================================

export async function getPredictionHistory(limit = 10) {
    return apiRequest(`/predictions?limit=${limit}`);
}


// ============================================================
// 6. TRAIN MODEL USING CSV FILE
// ============================================================

export async function trainModel(file) {
    const formData = new FormData();

    formData.append("file", file);

    return apiRequest("/train", {
        method: "POST",
        body: formData
    });
}
