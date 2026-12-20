"use client";

import { Trash2 } from "lucide-react";

export function DeleteAccountDialog() {
  return (
    <section className="flex flex-col justify-between rounded-3xl bg-white/90 p-6 text-neutral-900 shadow-sm backdrop-blur-md">
      <div>
        <h2 className="text-base font-semibold text-neutral-900">Delete Account</h2>
        <p className="mt-1 text-xs text-neutral-500">
          Permanently remove your account and all associated screening data. This
          action cannot be undone.
        </p>
      </div>

      <div className="mt-5">
        <button
          type="button"
          className="inline-flex items-center gap-2 rounded-full border border-red-300 bg-red-50 px-4 py-2 text-xs font-semibold text-red-700 transition-colors hover:bg-red-600 hover:text-white"
        >
          <Trash2 className="h-3.5 w-3.5" />
          Delete Account
        </button>
      </div>
    </section>
  );
}

export default DeleteAccountDialog;
