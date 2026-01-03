export { ApiError } from "./errors";
export * from "@/api/backend";

/** Whether this is the website, where everything happens in the browser. */
export const isWeb = import.meta.env.MODE === "web";
