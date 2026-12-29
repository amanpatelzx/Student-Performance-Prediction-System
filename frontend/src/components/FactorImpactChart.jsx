import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function CustomTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null;
  const item = payload[0].payload;
  const isRisk = item.direction === "increases_risk";

  return (
    <div className="bg-white border border-slate-200 rounded-lg shadow-md px-3 py-2 text-xs max-w-xs">
      <div className="font-semibold text-slate-900">{item.label}</div>
      <div className="text-slate-600 mt-0.5">
        Student value: <span className="font-medium text-slate-800">{item.value}</span>
      </div>
      <div
        className={`mt-1 font-medium ${isRisk ? "text-rose-600" : "text-teal-600"}`}
      >
        {isRisk ? "Pushes toward At-Risk" : "Reduces At-Risk probability"}:{" "}
        <span className="tabular-nums">
          {item.impact >= 0 ? "+" : ""}
          {item.impact.toFixed(3)}
        </span>
      </div>
    </div>
  );
}

export default function FactorImpactChart({ factors }) {
  if (!factors || factors.length === 0) {
    return (
      <div className="text-sm text-slate-500 py-8 text-center">
        No factor attribution data available.
      </div>
    );
  }

  // Keep order from largest absolute impact at top
  const data = factors.map((f) => ({
    ...f,
    shortLabel: f.label.length > 24 ? `${f.label.slice(0, 22)}…` : f.label,
  }));

  const maxAbs = Math.max(...data.map((d) => Math.abs(d.impact)), 0.05);
  const domainPad = maxAbs * 1.18;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Top 6 Local Factor Impacts
          </h3>
          <p className="text-xs text-slate-500">
            Individual contributions pushing this student&apos;s risk score up or down
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs">
          <span className="inline-flex items-center gap-1.5 text-slate-600">
            <span className="h-2.5 w-2.5 rounded-sm bg-teal-600" />
            Reduces Risk
          </span>
          <span className="inline-flex items-center gap-1.5 text-slate-600">
            <span className="h-2.5 w-2.5 rounded-sm bg-rose-600" />
            Increases Risk
          </span>
        </div>
      </div>

      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 4, right: 16, left: 8, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
            <XAxis
              type="number"
              domain={[-domainPad, domainPad]}
              tick={{ fontSize: 11, fill: "#64748b" }}
              tickFormatter={(v) => v.toFixed(2)}
            />
            <YAxis
              type="category"
              dataKey="shortLabel"
              width={150}
              tick={{ fontSize: 11, fill: "#334155" }}
            />
            <ReferenceLine x={0} stroke="#475569" strokeWidth={1.25} />
            <Tooltip content={<CustomTooltip />} />
            <Bar dataKey="impact" radius={[4, 4, 4, 4]} barSize={20}>
              {data.map((entry) => (
                <Cell
                  key={entry.feature}
                  fill={entry.direction === "increases_risk" ? "#e11d48" : "#0d9488"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 pt-1">
        {factors.map((f) => {
          const isRisk = f.direction === "increases_risk";
          return (
            <div
              key={f.feature}
              className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-slate-50 border border-slate-100 text-xs"
            >
              <span className="text-slate-700 truncate">
                <span className="font-medium">{f.label}:</span> {f.value}
              </span>
              <span
                className={`font-semibold tabular-nums shrink-0 ${
                  isRisk ? "text-rose-600" : "text-teal-600"
                }`}
              >
                {f.impact >= 0 ? "+" : ""}
                {f.impact.toFixed(3)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
