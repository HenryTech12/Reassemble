import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Reassemble",
  description: "Digital reconstruction of shredded documents",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">
        <header className="sticky top-0 z-30 border-b border-black bg-gradient-to-b from-[#3d424a] to-[#25282d]">
          <div className="max-w-[1600px] mx-auto px-3 h-9 flex items-center gap-3 text-[12px]">
            <Link href="/" className="font-bold tracking-wide text-white flex items-center gap-2">
              <span className="inline-block w-3 h-3 bg-[#c0262c] shadow-[0_0_6px_#c0262c]" aria-hidden />
              REASSEMBLE
            </Link>
            <span className="text-[#9aa3ad] hidden sm:inline">Document Restoration Workstation</span>
            <div className="flex-1" />
            <a className="text-[#9aa3ad] hover:text-white" href="https://github.com/henrytech12/reassemble">source</a>
          </div>
        </header>
        <main className="max-w-[1600px] mx-auto px-2 sm:px-3 py-3">{children}</main>
      </body>
    </html>
  );
}
