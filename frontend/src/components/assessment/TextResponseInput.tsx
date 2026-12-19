"use client";

export function TextResponseInput() {
  return (
    <div className="flex flex-col rounded-2xl border border-neutral-200 bg-neutral-50 p-4">
      <label className="mb-2 text-xs font-semibold text-neutral-700">
        Written Response
      </label>
      <textarea
        rows={5}
        placeholder="Type your response here..."
        className="w-full flex-1 resize-none rounded-xl border border-neutral-200 bg-white p-3 text-sm text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-900 focus:outline-none"
      />
    </div>
  );
}

export default TextResponseInput;
