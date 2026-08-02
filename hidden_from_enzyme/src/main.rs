use tokenizers::Tokenizer;

fn main() {
    let sources: Vec<String> =
        postcard::from_bytes(include_bytes!("../../datasets/sources.bin")).unwrap();
    let tokenizer = Tokenizer::from_file("../tokenizer.json").unwrap();

    let mut sources_tokenized: Vec<Vec<u32>> = vec![];
    for source in sources {
        if source.len() < 128 {
            continue;
        }

        let enc = tokenizer.encode(source, false).unwrap();
        let ids = enc.get_ids().to_vec();
        sources_tokenized.push(ids);
    }

    let encoded = postcard::to_allocvec(&sources_tokenized).unwrap();

    std::fs::write("../datasets/sources_tokenized.bin", encoded).unwrap();
}
