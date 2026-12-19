"use client";

export function EditProfileForm() {
  return (
    <section className="rounded-3xl bg-white/90 p-6 text-neutral-900 shadow-sm backdrop-blur-md">
      <h2 className="text-base font-semibold">Edit Profile</h2>
      <p className="mt-1 text-xs text-neutral-500">
        Update your display name and contact email
      </p>

      <form className="mt-4 space-y-3">
        <div>
          <label className="mb-1 block text-xs font-medium text-neutral-700">
            Display Name
          </label>
          <input
            type="text"
            defaultValue="Researcher"
            className="w-full rounded-xl border border-neutral-200 bg-white px-3.5 py-2 text-sm text-neutral-900 focus:border-neutral-900 focus:outline-none"
          />
        </div>
        <div>
          <label className="mb-1 block text-xs font-medium text-neutral-700">
            Email Address
          </label>
          <input
            type="email"
            defaultValue="researcher@psycheai.org"
            className="w-full rounded-xl border border-neutral-200 bg-white px-3.5 py-2 text-sm text-neutral-900 focus:border-neutral-900 focus:outline-none"
          />
        </div>
        <button
          type="button"
          className="mt-2 rounded-full bg-[#4F735C] px-5 py-2 text-xs font-semibold text-[#F2EDE7] transition-opacity hover:opacity-90"
        >
          Save Changes
        </button>
      </form>
    </section>
  );
}

export default EditProfileForm;
