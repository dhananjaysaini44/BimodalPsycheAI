export function errorHandler(error: unknown): string {
  return error instanceof Error ? error.message : "Unknown error";
}

