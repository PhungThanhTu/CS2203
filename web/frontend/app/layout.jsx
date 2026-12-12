import "./globals.css";
import "katex/dist/katex.min.css";

export const metadata = {
  title: "Ada-CM · RAF-DB under missing labels",
  description:
    "Showcase of a semi-supervised facial expression recogniser trained on " +
    "RAF-DB with 100, 400, 2000 or 4000 labelled images.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
