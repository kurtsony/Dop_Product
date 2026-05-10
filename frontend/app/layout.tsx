import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Precision Pharmacovigilance | Clinical Dashboard",
  description: "Multimodal Late-Fusion Cross-Modal Attention ADR System",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body>{children}</body>
    </html>
  );
}
