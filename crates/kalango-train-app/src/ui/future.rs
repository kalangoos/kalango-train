//! Treino, Modelos and Avaliações: the pages of each section, one at a time.

use std::cell::Cell;
use std::rc::Rc;

use gtk::prelude::*;

use super::widgets::vbox;
use super::Ctx;
use crate::vm_future::{self, Page};

pub struct Future {
    pub root: gtk::Box,
    ctx: Rc<Ctx>,
    pages: Vec<Page>,
    stack: gtk::Stack,
    current: Cell<usize>,
    cycle: Vec<(&'static str, super::cycle::CyclePage)>,
}

impl Future {
    pub fn new(ctx: Rc<Ctx>, section: &str) -> Rc<Self> {
        let pages = vm_future::pages(section);
        let root = vbox(0);
        root.set_vexpand(true);
        let stack = gtk::Stack::new();
        stack.set_vexpand(true);
        stack.set_hexpand(true);
        let mut cycle = Vec::new();
        for p in &pages {
            let c = match p.key {
                "compose" => super::compose::compose_page(&ctx, p.title),
                "models" => super::cycle::models_page(&ctx, p.subtitle),
                "jobs" => super::jobs::jobs_page(&ctx),
                "rewards" => super::rewards::rewards_page(&ctx, p.title, p.subtitle),
                "run" => super::monitor::run_page(&ctx),
                "evals" => super::evals::evals_page(&ctx, p.subtitle),
                "export" => super::export::export_page(&ctx, p.subtitle),
                "remote" => super::remote::remote_page(&ctx, p.subtitle),
                "compare" => super::compare::compare_page(&ctx),
                "lab" => super::lab::lab_page(&ctx),
                "timeline" => super::timeline::timeline_page(&ctx),
                other => unreachable!("{other} has no page"),
            };
            stack.add_named(&c.root, Some(p.key));
            cycle.push((p.key, c));
        }
        root.append(&stack);
        Rc::new(Future {
            root,
            ctx,
            pages,
            stack,
            current: Cell::new(0),
            cycle,
        })
    }

    pub fn pages(&self) -> &[Page] {
        &self.pages
    }

    pub fn key(&self) -> &'static str {
        self.pages.get(self.current.get()).map_or("", |p| p.key)
    }

    pub fn show(&self, key: Option<&str>) {
        if let Some(i) = key.and_then(|k| self.pages.iter().position(|p| p.key == k)) {
            self.current.set(i);
            self.stack.set_visible_child_name(self.pages[i].key);
        }
        // picking the page again goes back to what it shows first (the list, in a narrow window)
        if let Some((_, c)) = self.cycle.iter().find(|(k, _)| *k == self.key()) {
            (c.home)();
        }
        self.ctx.refresh_selectors();
    }

    pub fn apply_layout(&self) {
        for (_, c) in &self.cycle {
            (c.relayout)();
        }
    }
}
