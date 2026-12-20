type ErrorToastProps = {
  message: string | null;
};

export function ErrorToast({ message }: ErrorToastProps) {
  if (!message) return null;

  return (
    <p
      role="alert"
      className="fixed inset-x-4 bottom-4 z-50 mx-auto max-w-2xl rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-900 shadow-xl"
    >
      {message}
    </p>
  );
}
