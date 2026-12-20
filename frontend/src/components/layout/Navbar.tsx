"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { LayoutDashboard, Moon, Sun } from "lucide-react";
import { useTheme } from "@/context/ThemeContext";

export function Navbar() {
  const { theme, toggleTheme } = useTheme();
  const [visible, setVisible] = useState(true);
  const [overStepIn, setOverStepIn] = useState(true);
  const lastScrollY = useRef(0);

  useEffect(() => {
    let ticking = false;

    const updateNavbar = () => {
      const currentY = window.scrollY;
      setOverStepIn(window.location.pathname === "/" && currentY < window.innerHeight * 3.8);

      if (currentY <= 40) {
        setVisible(true);
      } else if (Math.abs(currentY - lastScrollY.current) >= 6) {
        setVisible(currentY < lastScrollY.current);
      }
      lastScrollY.current = currentY;
      ticking = false;
    };

    const handleScroll = () => {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(updateNavbar);
      }
    };

    updateNavbar();
    window.addEventListener("scroll", handleScroll, { passive: true });
    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  const scrollToSection = (e: React.MouseEvent<HTMLAnchorElement>, id: string) => {
    if (window.location.pathname === "/") {
      const target = document.getElementById(id);
      if (target) {
        e.preventDefault();
        if (id === "step-in-section") {
          const rect = target.getBoundingClientRect();
          const outroTop = rect.top + window.scrollY + rect.height - window.innerHeight;
          window.scrollTo({ top: Math.max(0, outroTop), behavior: "smooth" });
        } else {
          const top = target.getBoundingClientRect().top + window.scrollY;
          window.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
        }
      }
    }
  };

  const textColor = overStepIn ? "text-black" : "text-white";
  const mutedTextColor = overStepIn
    ? "text-neutral-800 hover:text-black"
    : "text-neutral-200 hover:text-white";
  const signupClass = overStepIn
    ? "rounded-full bg-black px-5 py-2 text-base font-semibold text-white transition-opacity hover:opacity-85"
    : "rounded-full bg-white px-5 py-2 text-base font-semibold text-neutral-900 transition-opacity hover:opacity-90";

  return (
    <header
      className={`fixed top-0 left-0 right-0 z-50 h-20 w-full bg-transparent transition-all duration-300 ${
        visible ? "translate-y-0" : "-translate-y-full"
      }`}
    >
      <nav className="mx-auto flex h-full max-w-6xl items-center justify-between px-4 sm:px-6">
        <Link
          href="/#step-in-section"
          onClick={(e) => scrollToSection(e, "step-in-section")}
          className={`text-xl font-bold tracking-tight transition-opacity hover:opacity-85 ${textColor}`}
        >
          Home
        </Link>

        <div className={`hidden items-center gap-8 text-base font-medium md:flex ${mutedTextColor}`}>
          <Link
            href="/#how-it-works"
            onClick={(e) => scrollToSection(e, "how-it-works")}
            className="transition-colors"
          >
            How It Works
          </Link>
          <Link
            href="/#methodology"
            onClick={(e) => scrollToSection(e, "methodology")}
            className="transition-colors"
          >
            Methodology
          </Link>
          <Link
            href="/#privacy"
            onClick={(e) => scrollToSection(e, "privacy")}
            className="transition-colors"
          >
            Privacy
          </Link>
        </div>

        <div className="flex h-full items-center gap-4">
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            className={`inline-flex h-10 w-10 items-center justify-center rounded-full transition-colors ${
              overStepIn
                ? "text-black hover:bg-black/10"
                : "text-white hover:bg-white/10"
            }`}
          >
            {theme === "dark" ? <Sun className="h-5 w-5" /> : <Moon className="h-5 w-5" />}
          </button>
          <Link
            href="/dashboard"
            aria-label="Dashboard"
            className={`inline-flex h-full items-center gap-2.5 px-4 text-base font-medium transition-colors ${
              overStepIn
                ? "text-black hover:bg-black/10"
                : "text-white hover:bg-white/10"
            }`}
          >
            <LayoutDashboard className="h-6 w-6" />
            <span className="hidden sm:inline">Dashboard</span>
          </Link>
          <Link
            href="/login"
            className={`rounded-full px-4 py-2 text-base font-medium transition-colors ${mutedTextColor}`}
          >
            Log in
          </Link>
          <Link href="/signup" className={signupClass}>
            Sign up
          </Link>
        </div>
      </nav>
    </header>
  );
}

export default Navbar;
