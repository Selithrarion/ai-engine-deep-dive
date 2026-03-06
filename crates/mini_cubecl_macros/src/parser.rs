use crate::visitor::KernelVisitor;
use heck::ToPascalCase;
use quote::quote;
use syn::{visit::Visit, FnArg, Ident, ItemFn, Pat, Type};

pub(crate) fn parse_kernel(item_fn: &ItemFn) -> proc_macro2::TokenStream {
    let fn_name = &item_fn.sig.ident;
    let kernel_struct_name = Ident::new(&fn_name.to_string().to_pascal_case(), fn_name.span());

    let mut input_bindings = Vec::new();
    let mut output_bindings = Vec::new();

    for arg in &item_fn.sig.inputs {
        let FnArg::Typed(pat_type) = arg else {
            continue;
        };
        let Pat::Ident(pat_ident) = &*pat_type.pat else {
            continue;
        };
        let Type::Reference(type_ref) = &*pat_type.ty else {
            continue;
        };

        let arg_name = &pat_ident.ident;
        let elem_type = quote! { mini_cubecl::ir::Elem::F32 };

        if type_ref.mutability.is_some() {
            output_bindings.push((arg_name.clone(), elem_type));
        } else {
            input_bindings.push((arg_name.clone(), elem_type));
        }
    }

    let mut visitor = KernelVisitor::new(&input_bindings, &output_bindings);
    visitor.visit_block(&item_fn.block);
    let builder_body = visitor.tokens;

    quote! {
        #[allow(clippy::needless_question_mark)]
        pub struct #kernel_struct_name;

         impl mini_cubecl::Kernel for #kernel_struct_name {
             fn build() -> mini_cubecl::ir::KernelDefinition {
                 #builder_body
    
                 let cube_dim = mini_cubecl::ir::CubeDim::new_1d(256);
                 let options = mini_cubecl::ir::KernelOptions {
                     kernel_name: stringify!(#fn_name).to_string(),
                 };
                 builder.finish(cube_dim, options)
            }
        }
    }
}
