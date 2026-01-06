import {
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { useNavigate } from "react-router";

export interface ImageQuery {
  /** Distinguishes one dropped image from the next in query keys. */
  id: number;
  file: File;
  previewUrl: string;
}

interface ImageQueryValue {
  image: ImageQuery | null;
  searchByImage: (file: File) => void;
}

const ImageQueryContext = createContext<ImageQueryValue | null>(null);

export function useImageQuery(): ImageQueryValue {
  const value = useContext(ImageQueryContext);
  if (!value) throw new Error("useImageQuery must be used inside ImageQueryProvider");
  return value;
}

let nextId = 1;

/** Keeps the example image while the user moves between pages; a URL can't hold it. */
export function ImageQueryProvider({ children }: { children: ReactNode }) {
  const [image, setImage] = useState<ImageQuery | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    if (!image) return;
    return () => URL.revokeObjectURL(image.previewUrl);
  }, [image]);

  const searchByImage = useCallback(
    (file: File) => {
      setImage({ id: nextId++, file, previewUrl: URL.createObjectURL(file) });
      void navigate("/search?image=1");
    },
    [navigate],
  );
  const value = useMemo(() => ({ image, searchByImage }), [image, searchByImage]);
  return <ImageQueryContext value={value}>{children}</ImageQueryContext>;
}
