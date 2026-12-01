CREATE TABLE localmind.indexes (
    name text PRIMARY KEY,
    embedding_model text NOT NULL,
    embedding_revision text NOT NULL,
    dimensions integer NOT NULL CHECK (dimensions BETWEEN 1 AND 16000),
    UNIQUE (name, dimensions)
);
CREATE TABLE localmind.documents (
    index_name text NOT NULL REFERENCES localmind.indexes(name),
    document_id text NOT NULL,
    source_id text,
    relative_path text,
    fingerprint text,
    PRIMARY KEY (index_name, document_id)
);
CREATE INDEX documents_source ON localmind.documents(index_name, source_id);
CREATE TABLE localmind.chunks (
    index_name text NOT NULL,
    chunk_id text NOT NULL,
    document_id text NOT NULL,
    text text NOT NULL,
    metadata jsonb NOT NULL,
    dimensions integer NOT NULL,
    embedding public.vector NOT NULL,
    PRIMARY KEY (index_name, chunk_id),
    FOREIGN KEY (index_name, document_id)
        REFERENCES localmind.documents(index_name, document_id) ON DELETE CASCADE,
    FOREIGN KEY (index_name, dimensions) REFERENCES localmind.indexes(name, dimensions),
    CHECK (public.vector_dims(embedding) = dimensions),
    CHECK (public.vector_norm(embedding) > 0)
);
CREATE INDEX chunks_document ON localmind.chunks(index_name, document_id);
