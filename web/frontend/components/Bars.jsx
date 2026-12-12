"use client";

function format(p) {
  if (p < 0.00005) return "<0.01%";
  return `${(p * 100).toFixed(2)}%`;
}

export default function Bars({ items, highlight }) {
  const max = Math.max(...items.map((i) => i.p), 0.0001);
  return (
    <div className="bars">
      {items.map((item) => {
        const top = highlight === item.label;
        return (
          <div key={item.label} className={`bar${top ? " top" : ""}`}>
            <span className="lab">{item.label}</span>
            <span className="track">
              <span
                className="fill"
                style={{
                  width:
                    item.p < 0.00005
                      ? "0%"
                      : `${Math.max((item.p / max) * 100, 1)}%`,
                }}
              />
            </span>
            <span className="val">{format(item.p)}</span>
          </div>
        );
      })}
    </div>
  );
}
