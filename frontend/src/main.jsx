
/**
 * Customer Churn Prediction - React Entry Point
 *
 * Purpose:
 * Initializes the React application and renders
 * the root App component inside the HTML document.
 */

import React from "react";
import ReactDOM from "react-dom/client";

import App from "./App";
import "./index.css";

ReactDOM.createRoot(
    document.getElementById("root")
).render(
    <React.StrictMode>
        <App />
    </React.StrictMode>
);
