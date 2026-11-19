import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EV Range Prediction | Physics-Informed Neural Network",
  description: "Predict EV range, SOC depletion, and energy consumption along real-world routes using a trained Physics-Informed Neural Network (PINN).",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 font-sans antialiased text-slate-900">
        {children}
      </body>
    </html>
  );
}
