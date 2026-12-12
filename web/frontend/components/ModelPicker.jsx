"use client";

const GROUPS = [
  ["adacm", "Ada-CM (semi-supervised)"],
  ["blur", "Ada-CM + blur"],
  ["supervised", "Supervised only"],
  ["frozen", "Starting point (no RAF-DB training)"],
];

export default function ModelPicker({
  models,
  value,
  onChange,
  label = "Model",
  style,
}) {
  return (
    <label className="field" style={style}>
      {label}
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        style={{ minWidth: 340 }}
      >
        {GROUPS.map(([family, text]) => {
          const items = models.filter((m) => m.family === family);
          if (!items.length) return null;
          return (
            <optgroup key={family} label={text}>
              {items.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </optgroup>
          );
        })}
      </select>
    </label>
  );
}
