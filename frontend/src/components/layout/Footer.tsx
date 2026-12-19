"use client";

import SignaturePenFooter from "@/components/ui/signature-pen-footer";

export function Footer() {
  return (
    <div className="w-full">
      <SignaturePenFooter
        word="PsycheAI"
        title="Thank you for being part of PsycheAI."
        description="Your voice contributes to a deeper understanding of human speech. Your assessment responses are processed through our AI-powered analysis pipeline to generate meaningful insights."
        actions={[
          { label: "Create free account", href: "/signup", variant: "secondary" },
          { label: "Log in", href: "/login", variant: "primary" },
        ]}
        brand="PsycheAI — Beyond words, lies a deeper story."
        links={[
          { label: "Dashboard", href: "/dashboard" },
          { label: "Privacy", href: "/privacy" },
          { label: "Terms", href: "/terms" },
        ]}
        theme="dark"
        background="#2F2F2F"
        foreground="#F2EDE7"
        accent="#4F735C"
        inkFrom="#8FA896"
        inkTo="#4F735C"
        height="100svh"
      />
    </div>
  );
}

export default Footer;
