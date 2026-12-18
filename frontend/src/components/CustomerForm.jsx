
/**
 * Customer Churn Prediction - Customer Form
 *
 * Purpose:
 * Collects customer information and submits it
 * to the backend for churn prediction.
 */

import { useState } from "react";

const initialForm = {
    customer_id: "",
    gender: "",
    senior_citizen: "",
    tenure_months: "",
    contract: "",
    internet_service: "",
    monthly_charges: "",
    total_charges: "",
    num_support_calls: "",
    late_payments: "",
    payment_method: "",
    retention_call_outcome: ""
};

function CustomerForm({ onSubmit, loading }) {
    const [formData, setFormData] = useState(initialForm);

    function handleChange(event) {
        const { name, value } = event.target;

        setFormData((previousData) => ({
            ...previousData,
            [name]: value
        }));
    }

    function handleSubmit(event) {
        event.preventDefault();

        const numberOrNull = (value) =>
            value === "" ? null : Number(value);

        const textOrNull = (value) =>
            value.trim() === "" ? null : value.trim();

        const customerData = {
            customer_id: textOrNull(formData.customer_id),
            gender: textOrNull(formData.gender),
            senior_citizen: numberOrNull(formData.senior_citizen),
            tenure_months: numberOrNull(formData.tenure_months),
            contract: textOrNull(formData.contract),
            internet_service: textOrNull(formData.internet_service),
            monthly_charges: numberOrNull(formData.monthly_charges),
            total_charges: numberOrNull(formData.total_charges),
            num_support_calls: numberOrNull(formData.num_support_calls),
            late_payments: numberOrNull(formData.late_payments),
            payment_method: textOrNull(formData.payment_method),
            retention_call_outcome: textOrNull(
                formData.retention_call_outcome
            )
        };

        onSubmit(customerData);
    }

    function handleReset() {
        setFormData(initialForm);
    }

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <h2>Customer Information</h2>
                    <p>Enter customer details to predict churn risk.</p>
                </div>
            </div>

            <form onSubmit={handleSubmit}>
                <div className="form-grid">

                    <div className="form-group">
                        <label htmlFor="customer_id">Customer ID</label>
                        <input
                            id="customer_id"
                            name="customer_id"
                            type="text"
                            placeholder="Example: C1500"
                            value={formData.customer_id}
                            onChange={handleChange}
                        />
                    </div>

                    <div className="form-group">
                        <label htmlFor="gender">Gender</label>
                        <select
                            id="gender"
                            name="gender"
                            value={formData.gender}
                            onChange={handleChange}
                        >
                            <option value="">Select gender</option>
                            <option value="Male">Male</option>
                            <option value="Female">Female</option>
                            <option value="Unknown">Unknown</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label htmlFor="senior_citizen">
                            Senior Citizen
                        </label>
                        <select
                            id="senior_citizen"
                            name="senior_citizen"
                            value={formData.senior_citizen}
                            onChange={handleChange}
                        >
                            <option value="">Select option</option>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label htmlFor="tenure_months">
                            Tenure (Months)
                        </label>
                        <input
                            id="tenure_months"
                            name="tenure_months"
                            type="number"
                            min="0"
                            placeholder="Example: 24"
                            value={formData.tenure_months}
                            onChange={handleChange}
                        />
                    </div>

                    <div className="form-group">
                        <label htmlFor="contract">Contract</label>
                        <select
                            id="contract"
                            name="contract"
                            value={formData.contract}
                            onChange={handleChange}
                        >
                            <option value="">Select contract</option>
                            <option value="Month-to-month">
                                Month-to-month
                            </option>
                            <option value="One year">One year</option>
                            <option value="Two year">Two year</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label htmlFor="internet_service">
                            Internet Service
                        </label>
                        <select
                            id="internet_service"
                            name="internet_service"
                            value={formData.internet_service}
                            onChange={handleChange}
                        >
                            <option value="">Select service</option>
                            <option value="DSL">DSL</option>
                            <option value="Fiber optic">Fiber optic</option>
                            <option value="None">None</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label htmlFor="monthly_charges">
                            Monthly Charges
                        </label>
                        <input
                            id="monthly_charges"
                            name="monthly_charges"
                            type="number"
                            min="0"
                            step="0.01"
                            placeholder="Example: 89.50"
                            value={formData.monthly_charges}
                            onChange={handleChange}
                        />
                    </div>

                    <div className="form-group">
                        <label htmlFor="total_charges">
                            Total Charges
                        </label>
                        <input
                            id="total_charges"
                            name="total_charges"
                            type="number"
                            min="0"
                            step="0.01"
                            placeholder="Example: 1074.00"
                            value={formData.total_charges}
                            onChange={handleChange}
                        />
                    </div>

                    <div className="form-group">
                        <label htmlFor="num_support_calls">
                            Support Calls
                        </label>
                        <input
                            id="num_support_calls"
                            name="num_support_calls"
                            type="number"
                            min="0"
                            placeholder="Example: 3"
                            value={formData.num_support_calls}
                            onChange={handleChange}
                        />
                    </div>

                    <div className="form-group">
                        <label htmlFor="late_payments">
                            Late Payments
                        </label>
                        <input
                            id="late_payments"
                            name="late_payments"
                            type="number"
                            min="0"
                            placeholder="Example: 2"
                            value={formData.late_payments}
                            onChange={handleChange}
                        />
                    </div>

                    <div className="form-group">
                        <label htmlFor="payment_method">
                            Payment Method
                        </label>
                        <select
                            id="payment_method"
                            name="payment_method"
                            value={formData.payment_method}
                            onChange={handleChange}
                        >
                            <option value="">Select payment</option>
                            <option value="Credit card">Credit card</option>
                            <option value="Bank transfer">Bank transfer</option>
                            <option value="UPI">UPI</option>
                            <option value="Cash">Cash</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label htmlFor="retention_call_outcome">
                            Retention Call Outcome
                        </label>
                        <select
                            id="retention_call_outcome"
                            name="retention_call_outcome"
                            value={formData.retention_call_outcome}
                            onChange={handleChange}
                        >
                            <option value="">Select outcome</option>
                            <option value="Not contacted">Not contacted</option>
                            <option value="Won">Won</option>
                            <option value="Lost">Lost</option>
                        </select>
                    </div>

                </div>

                <div className="form-actions">
                    <button
                        type="button"
                        className="button button-secondary"
                        onClick={handleReset}
                        disabled={loading}
                    >
                        Clear Form
                    </button>

                    <button
                        type="submit"
                        className="button button-primary"
                        disabled={loading}
                    >
                        {loading ? "Predicting..." : "Predict Churn"}
                    </button>
                </div>
            </form>
        </section>
    );
}

export default CustomerForm;
