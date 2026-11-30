import { useState } from "react";
import { dateTime, decimal, signed } from "../services/format.js";

function topCoefficients(model, count = 4) {
  const coefficients = model?.metrics?.coefficients || {};
  return Object.entries(coefficients)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, count);
}

export default function RankerPanel({ status, onTrain, onActivate, onDeactivate }) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);
  const run = async (action) => {
    setBusy(true);
    setMessage(null);
    try {
      const result = await action();
      if (result?.reason) setMessage(result.reason);
    } catch (error) {
      setMessage(error.message);
    } finally {
      setBusy(false);
    }
  };
  const active = status.active;

  return (
    <section className="card">
      <h2 className="headline-sm">Learned ranker</h2>
      <p className="body-sm muted">
        A logistic ranking model trained on judge labels, exploration samples and 👍/👎 on evidence. A new model
        goes live only when cross-validated nDCG beats the current ranker with {status.models[0]?.metrics?.promotion_confidence
          ? `${Math.round(status.models[0].metrics.promotion_confidence * 100)}%`
          : "statistical"} confidence; otherwise the α·β·γ heuristic ranks.
      </p>
      <p className="body-md">
        {active ? (
          <>
            Live: <strong>model #{active.id}</strong> trained on {active.examples} labels from {active.queries}{" "}
            questions, cv nDCG {decimal(active.metrics.cv_ndcg, 3)} vs {active.metrics.incumbent}{" "}
            {decimal(active.metrics.incumbent_ndcg, 3)}.
          </>
        ) : (
          <>
            Live: <strong>α·β·γ heuristic</strong>. {status.labelled_examples} of {status.min_examples} labels
            collected before the first training run.
          </>
        )}
      </p>
      {active && (
        <p className="body-sm muted">
          Strongest features:{" "}
          {topCoefficients(active)
            .map(([name, value]) => `${name} ${signed(value, 2)}`)
            .join(" · ")}
        </p>
      )}
      <div className="row-gap">
        <button type="button" className="btn-ghost" disabled={busy} onClick={() => run(onTrain)}>
          Train now
        </button>
        {active && (
          <button type="button" className="btn-ghost" disabled={busy} onClick={() => run(onDeactivate)}>
            Fall back to heuristic
          </button>
        )}
      </div>
      {message && <p className="body-sm">{message}</p>}
      {status.models.length > 0 && (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>When</th>
                <th>Status</th>
                <th>Labels</th>
                <th>cv nDCG</th>
                <th>Incumbent</th>
                <th>Gain (lower bound)</th>
                <th>AUC</th>
                <th>Note</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {status.models.map((model) => (
                <tr key={model.id}>
                  <td>#{model.id}</td>
                  <td>{dateTime(model.created_at)}</td>
                  <td>{model.status}</td>
                  <td>{model.examples}</td>
                  <td>{decimal(model.metrics.cv_ndcg, 3)}</td>
                  <td>
                    {model.metrics.incumbent} {decimal(model.metrics.incumbent_ndcg, 3)}
                  </td>
                  <td>
                    {signed(model.metrics.cv_gain, 3)} ({signed(model.metrics.cv_gain_lower_bound, 3)})
                  </td>
                  <td>{decimal(model.metrics.cv_auc, 2)}</td>
                  <td className="note-cell">{model.note}</td>
                  <td>
                    {model.status !== "active" && (
                      <button type="button" className="btn-link" disabled={busy} onClick={() => run(() => onActivate(model.id))}>
                        Activate
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
