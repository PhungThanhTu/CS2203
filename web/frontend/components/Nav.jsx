"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  ["/train", "Train"],
  ["/test", "Test"],
  ["/demo", "Demo"],
];

export default function Nav() {
  const path = usePathname();
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand">
          Ada-CM <span>· RAF-DB under missing labels</span>
        </div>
        <nav className="nav">
          {LINKS.map(([href, label]) => (
            <Link
              key={href}
              href={href}
              className={path === href ? "active" : ""}
            >
              {label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
