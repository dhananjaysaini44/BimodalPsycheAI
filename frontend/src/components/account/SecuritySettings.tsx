"use client";

import { ShieldCheck } from "lucide-react";

export function SecuritySettings() {
  return (
    <section className="rounded-3xl bg-white/90 p-6 text-neutral-900 shadow-sm backdrop-blur-md">
      <div className="flex items-center justify-between">
        <h2 className="text-base font-semibold">Security Settings</h2>
        <ShieldCheck className="h-4 w-4 text-neutral-700" />
      </div>
      <p className="mt-1 text-xs text-neutral-500">
        Manage password and session security
      </p>

      <div className="mt-4 space-y-3">
        <div className="flex items-center justify-between rounded-2xl bg-neutral-100 px-4 py-3">
          <div>
            <p className="text-xs font-semibold text-neutral-900">Password</p>
            <p className="text-[11px] text-neutral-500">Last updated 30 days ago</p>
          </div>
          <button
            type="button"
            className="rounded-full border border-neutral-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-neutral-800 hover:bg-neutral-900 hover:text-white"
          >
            Update
          </button>
        </div>
      </div>
    </section>
  );
}

export default SecuritySettings;
