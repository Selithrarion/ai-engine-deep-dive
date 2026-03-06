use quote::quote;
use std::collections::HashMap;
use syn::{
    visit::{self, Visit},
    BinOp, Block, Expr, ExprAssign, ExprForLoop, ExprIf, ExprLit, Ident, Lit, Pat, Stmt, Type, UnOp,
};

pub(crate) struct KernelVisitor {
    pub(crate) tokens: proc_macro2::TokenStream,
    scopes: Vec<HashMap<String, Ident>>,
    tmp_counter: usize,
}

// TODO: add shared memory and barrier

impl KernelVisitor {
    pub(crate) fn new(
        input_bindings: &[(Ident, proc_macro2::TokenStream)],
        output_bindings: &[(Ident, proc_macro2::TokenStream)],
    ) -> Self {
        let mut tokens = quote! {
            let mut builder = mini_cubecl::core::IRBuilder::new();
        };
        let mut scopes = vec![HashMap::new()];

        for (name, ty) in input_bindings {
            let var_name = Ident::new(&format!("{}_var", name), name.span());
            tokens.extend(quote! { let #var_name = builder.input_array(#ty); });
            scopes
                .first_mut()
                .expect("scopes should not be empty")
                .insert(name.to_string(), var_name);
        }

        for (name, ty) in output_bindings {
            let var_name = Ident::new(&format!("{}_var", name), name.span());
            tokens.extend(quote! { let #var_name = builder.output_array(#ty); });
            scopes
                .first_mut()
                .expect("scopes should not be empty")
                .insert(name.to_string(), var_name);
        }

        Self {
            tokens,
            scopes,
            tmp_counter: 0,
        }
    }

    fn enter_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn leave_scope(&mut self) {
        self.scopes.pop();
    }

    fn find_symbol(&self, name: &str) -> Option<&Ident> {
        for scope in self.scopes.iter().rev() {
            if let Some(ident) = scope.get(name) {
                return Some(ident);
            }
        }
        None
    }

    fn next_tmp(&mut self) -> Ident {
        let id = self.tmp_counter;
        self.tmp_counter += 1;
        Ident::new(&format!("__tmp_{}", id), proc_macro2::Span::call_site())
    }

    fn parse_assign_stmt(&mut self, expr_assign: &ExprAssign) {
        match &*expr_assign.left {
            Expr::Index(index_expr) => {
                let array = self.parse_expr_to_var(&index_expr.expr);
                let index = self.parse_expr_to_var(&index_expr.index);
                let value = self.parse_expr_to_var(&expr_assign.right);

                self.tokens
                    .extend(quote! { builder.write_global(#array.clone(), #index.clone(), #value.clone()); });
            }
            // todo: write_local or phi nodes
            Expr::Path(path_expr) => {
                if let Some(ident) = path_expr.path.get_ident() {
                    let var_name = ident.to_string();
                    let value = self.parse_expr_to_var(&expr_assign.right);

                    let new_ir_var_ident =
                        Ident::new(&format!("{}_var", var_name), ident.span());

                    self.tokens.extend(quote! {
                        let #new_ir_var_ident = #value.clone();
                    });

                    self.scopes
                        .last_mut()
                        .expect("scopes should not be empty")
                        .insert(var_name, new_ir_var_ident);
                }
            }
            _ => self
                .tokens
                .extend(quote! { todo!("unsupported assign left side") }),
        }
    }

    fn parse_expr_to_var(&mut self, expr: &Expr) -> Ident {
        match expr {
            Expr::Path(expr_path) => {
                if let Some(ident) = expr_path.path.get_ident() {
                    let name = ident.to_string();
                    if let Some(ir_var) = self.find_symbol(&name) {
                        return ir_var.clone();
                    }
                }
                let tmp = self.next_tmp();
                self.tokens
                    .extend(quote! { let #tmp = todo!("unresolved symbol or complex path"); });
                tmp
            }
            Expr::Binary(expr_binary) => {
                let lhs = self.parse_expr_to_var(&expr_binary.left);
                let rhs = self.parse_expr_to_var(&expr_binary.right);
                let tmp = self.next_tmp();

                let op = match expr_binary.op {
                    BinOp::Add(_) => quote! { builder.add(#lhs.clone(), #rhs.clone()) },
                    BinOp::Lt(_) => quote! { builder.less_than(#lhs.clone(), #rhs.clone()) },
                    BinOp::Sub(_) => quote! { builder.sub(#lhs.clone(), #rhs.clone()) },
                    BinOp::Mul(_) => quote! { builder.mul(#lhs.clone(), #rhs.clone()) },
                    BinOp::Div(_) => quote! { builder.div(#lhs.clone(), #rhs.clone()) },
                    _ => quote! { todo!("unsupported binary operator") },
                };

                self.tokens.extend(quote! { let #tmp = #op; });
                tmp
            }
            Expr::Unary(expr_unary) => {
                let expr = self.parse_expr_to_var(&expr_unary.expr);
                let tmp = self.next_tmp();

                let op = match expr_unary.op {
                    UnOp::Neg(_) => quote! { builder.neg(#expr.clone()) },
                    UnOp::Not(_) => quote! { builder.not(#expr.clone()) },
                    _ => quote! { todo!("unsupported unary operator") },
                };

                self.tokens.extend(quote! { let #tmp = #op; });
                tmp
            }
            Expr::Paren(expr_paren) => self.parse_expr_to_var(&expr_paren.expr),
            Expr::Cast(expr_cast) => {
                let expr = self.parse_expr_to_var(&expr_cast.expr);
                let ty_tokens = self.parse_syn_type(&expr_cast.ty);
                let tmp = self.next_tmp();
                self.tokens
                    .extend(quote! { let #tmp = builder.cast(#expr.clone(), #ty_tokens); });
                tmp
            }
            Expr::Index(expr_index) => {
                let array = self.parse_expr_to_var(&expr_index.expr);
                let index = self.parse_expr_to_var(&expr_index.index);
                let tmp = self.next_tmp();
                self.tokens
                    .extend(quote! { let #tmp = builder.read_global(#array.clone(), #index.clone()); });
                tmp
            }
            Expr::Lit(expr_lit) => match &expr_lit.lit {
                Lit::Int(lit_int) => {
                    let tmp = self.next_tmp();
                    if let Ok(val) = lit_int.base10_parse::<u32>() {
                        self.tokens
                            .extend(quote! { let #tmp = builder.constant_u32(#val); });
                    } else {
                        self.tokens
                            .extend(quote! { let #tmp = todo!("integer literal out of u32 range"); });
                    }
                    tmp
                }
                Lit::Float(lit_float) => {
                    let tmp = self.next_tmp();
                    if let Ok(val) = lit_float.base10_parse::<f32>() {
                        self.tokens
                            .extend(quote! { let #tmp = builder.constant_f32(#val); });
                    } else {
                        self.tokens
                            .extend(quote! { let #tmp = todo!("failed to parse float literal"); });
                    }
                    tmp
                }
                _ => {
                    let tmp = self.next_tmp();
                    self.tokens
                        .extend(quote! { let #tmp = todo!("unsupported literal type"); });
                    tmp
                }
            },
            Expr::Call(expr_call) => {
                let tmp = self.next_tmp();
                if let Expr::Path(func_path) = &*expr_call.func {
                    if let Some(ident) = func_path.path.get_ident() {
                        let func_name = ident.to_string();
                        let builtin_type = match func_name.as_str() {
                            "get_global_id" => {
                                Some(quote! { mini_cubecl::ir::BuiltIn::GlobalInvocationId })
                            }
                            "get_local_id" => {
                                Some(quote! { mini_cubecl::ir::BuiltIn::LocalInvocationId })
                            }
                            "get_group_id" => {
                                Some(quote! { mini_cubecl::ir::BuiltIn::WorkgroupId })
                            }
                            "get_local_index" => {
                                let builtin =
                                    quote! { mini_cubecl::ir::BuiltIn::LocalInvocationIndex };
                                self.tokens
                                    .extend(quote! { let #tmp = builder.get_builtin(#builtin.clone()); });
                                return tmp;
                            }
                            _ => None,
                        };

                        if let Some(builtin) = builtin_type {
                            let vec_tmp = self.next_tmp();
                            self.tokens
                                .extend(quote! { let #vec_tmp = builder.get_builtin(#builtin.clone()); });

                            if let Some(arg) = expr_call.args.first() {
                                if let Expr::Lit(ExprLit {
                                    lit: Lit::Int(lit_int), ..
                                }) = arg
                                {
                                    if let Ok(index) = lit_int.base10_parse::<u8>() {
                                        self.tokens.extend(
                                            quote! { let #tmp = builder.extract(#vec_tmp, #index); },
                                        );
                                        return tmp;
                                    }
                                }
                            }
                            return vec_tmp;
                        }
                    }
                }
                self.tokens
                    .extend(quote! { let #tmp = todo!("unsupported function call"); });
                tmp
            }
            Expr::MethodCall(expr_method_call) => {
                let tmp = self.next_tmp();
                if expr_method_call.method == "len" {
                    let receiver = self.parse_expr_to_var(&expr_method_call.receiver);
                    self.tokens
                        .extend(quote! { let #tmp = builder.len(#receiver.clone()); });
                } else {
                    let method = &expr_method_call.method;
                    self.tokens.extend(
                        quote! { let #tmp = todo!("unsupported method call: .{}()", #method); },
                    );
                }
                tmp
            }
            Expr::Loop(_expr_loop) => {
                let tmp = self.next_tmp();
                self.tokens.extend(
                    quote! { let #tmp = todo!("loop expressions that return a value are not supported"); },
                );
                tmp
            }
            Expr::Block(_) => {
                let tmp = self.next_tmp();
                self.tokens.extend(
                    quote! { let #tmp = todo!("block expressions that return a value are not supported"); },
                );
                tmp
            }
            Expr::Macro(_) => {
                let tmp = self.next_tmp();
                self.tokens.extend(
                    quote! { let #tmp = todo!("macro calls are not supported in kernels"); },
                );
                tmp
            }
            _ => {
                let tmp = self.next_tmp();
                self.tokens.extend(
                    quote! { let #tmp = todo!("unsupported expression type"); },
                );
                tmp
            }
        }
    }

    fn visit_expr_if_stmt(&mut self, expr_if: &ExprIf) {
        let cond = self.parse_expr_to_var(&expr_if.cond);

        let mut then_visitor = self.fork();
        then_visitor.visit_block(&expr_if.then_branch);
        let then_tokens = then_visitor.tokens;

        if let Some((_, else_expr)) = &expr_if.else_branch {
            let mut else_visitor = self.fork();
            if let Expr::Block(else_block) = &**else_expr {
                else_visitor.visit_block(&else_block.block);
            } else if let Expr::If(nested_if) = &**else_expr {
                else_visitor.visit_expr_if_stmt(nested_if);
            }
            let else_tokens = else_visitor.tokens;

            self.tokens.extend(quote! {
                builder.if_else(
                    #cond.clone(),
                    |builder| { #then_tokens },
                    |builder| { #else_tokens }
                );
            });
        } else {
            self.tokens.extend(quote! {
                builder.if_stmt(#cond.clone(), |builder| { #then_tokens });
            });
        }
    }

    fn fork(&self) -> Self {
        Self {
            tokens: quote! {},
            scopes: self.scopes.clone(),
            tmp_counter: self.tmp_counter,
        }
    }

    fn visit_expr_for_loop_stmt(&mut self, expr_for: &ExprForLoop) {
        let Pat::Ident(pat_ident) = &*expr_for.pat else {
            self.tokens.extend(
                quote! { todo!("unsupported for loop pattern (only simple identifiers are supported)"); },
            );
            return;
        };

        let Expr::Range(range) = &*expr_for.expr else {
            self.tokens.extend(
                quote! { todo!("unsupported for loop expression (only ranges `start..end` are supported)"); },
            );
            return;
        };

        if let (Some(start), Some(end)) = (&range.start, &range.end) {
            let loop_var_name_str = pat_ident.ident.to_string();
            let loop_var_ir_ident =
                Ident::new(&format!("{}_var", loop_var_name_str), pat_ident.ident.span());

            let start_ir = self.parse_expr_to_var(start);
            let end_ir = self.parse_expr_to_var(end);

            let mut body_visitor = self.fork();
            body_visitor.enter_scope();
            body_visitor
                .scopes
                .last_mut()
                .expect("scopes should not be empty")
                .insert(loop_var_name_str, loop_var_ir_ident.clone());
            body_visitor.visit_block(&expr_for.body);
            body_visitor.leave_scope();
            let body_tokens = body_visitor.tokens;

            self.tokens.extend(quote! {
                 builder.for_loop(#start_ir.clone(), #end_ir.clone(), |builder, #loop_var_ir_ident| {
                     #body_tokens
                 });
             });
        } else {
            self.tokens
                .extend(quote! { todo!("unsupported for loop range syntax"); });
        }
    }

    fn parse_syn_type(&self, ty: &Type) -> proc_macro2::TokenStream {
        if let Type::Path(type_path) = ty {
            if let Some(ident) = type_path.path.get_ident() {
                return match ident.to_string().as_str() {
                    "f32" => quote! { mini_cubecl::ir::Type::Scalar(mini_cubecl::ir::Elem::F32) },
                    "u32" => quote! { mini_cubecl::ir::Type::Scalar(mini_cubecl::ir::Elem::U32) },
                    "bool" => quote! { mini_cubecl::ir::Type::Bool },
                    _ => quote! { todo!("unsupported cast type") },
                };
            }
        }
        quote! { todo!("unsupported complex cast type") }
    }
}

impl<'ast> Visit<'ast> for KernelVisitor {
    fn visit_block(&mut self, block: &'ast Block) {
        self.enter_scope();
        visit::visit_block(self, block);
        self.leave_scope();
    }

    fn visit_stmt(&mut self, stmt: &'ast Stmt) {
        match stmt {
            Stmt::Local(local) => {
                if let (Pat::Ident(pat_ident), Some(init)) = (&local.pat, &local.init) {
                    let var_name_str = pat_ident.ident.to_string();
                    let ir_var_ident =
                        Ident::new(&format!("{}_var", var_name_str), pat_ident.ident.span());
                    let rhs_ir_var = self.parse_expr_to_var(&init.expr);

                    self.tokens.extend(quote! {
                        let #ir_var_ident = #rhs_ir_var;
                    });

                    self.scopes
                        .last_mut()
                        .expect("scopes should not be empty")
                        .insert(var_name_str, ir_var_ident);
                }
            }
            Stmt::Expr(expr, _) => {
                if let Expr::If(expr_if) = expr {
                    self.visit_expr_if_stmt(expr_if);
                } else if let Expr::Assign(expr_assign) = expr {
                    self.parse_assign_stmt(expr_assign);
                } else if let Expr::ForLoop(expr_for) = expr {
                    self.visit_expr_for_loop_stmt(expr_for);
                } else if let Expr::Loop(expr_loop) = expr {
                    let mut body_visitor = self.fork();
                    body_visitor.visit_block(&expr_loop.body);
                    let body_tokens = body_visitor.tokens;
                    self.tokens.extend(quote! {
                         builder.loop_stmt(|builder| {
                             #body_tokens
                         });
                     });
                } else if let Expr::Break(_) = expr {
                    self.tokens.extend(quote! { builder.break_(); });
                } else if let Expr::Continue(_) = expr {
                    self.tokens.extend(quote! { builder.continue_(); });
                } else if let Expr::Return(expr_return) = expr {
                    if let Some(return_expr) = &expr_return.expr {
                        let value = self.parse_expr_to_var(return_expr);
                        self.tokens.extend(quote! {
                             builder.return_value(#value.clone());
                         });
                    } else {
                        self.tokens.extend(quote! {
                             builder.return_();
                         });
                    }
                }
            }
            _ => visit::visit_stmt(self, stmt),
        }
    }
}