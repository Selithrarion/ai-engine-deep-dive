mod parser;
mod visitor;

use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, ItemFn};

#[proc_macro_attribute]
pub fn cube(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut item_fn = parse_macro_input!(item as ItemFn);
    let generated_code = parser::parse_kernel(&item_fn);
    
    item_fn.block = syn::parse_quote!({
        unimplemented!("this function is a GPU kernel and can only be used to build a `KernelDefinition`");
    });

    let expanded = quote! {
         #item_fn
         #generated_code
     };

    TokenStream::from(expanded)
}